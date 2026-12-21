# Seppia Engineering Spec: Continuous Batched Decode (`B > 1`), 3-Tier Prompt Caching & Cloud OpenRouter Provider Hosting

**Status:** **FINAL (`v2.1` — `9.6 / 10` APPROVED after 4-Auditor Panel + 5th Final Gap-Check Auditor)**  
**Canonical Location:** `/home/lurenss/inkling-lab/specs/batched_decode.md` *(mirror to `seppia/docs/specs/batched_decode.md`)*  
**Target Silicon:** Primary hero **RTX PRO 6000 Blackwell (`sm_120`, 96 GiB GDDR7, `1,595 GB/s`, 188 SMs)**; full support for **RTX 4090 (`sm_89`, 24 GiB)**, **RTX 3090 (`sm_86`, 24 GiB)**, and any `sm_80+` / `sm_120a+` GPU.  
**Model Scope & Generality:** 100% model-agnostic core for **all decoder-only & multimodal-prefill LLMs** — pure Dense (Llama/Qwen/Mistral), pure MoE (Mixtral/Qwen-MoE), compressed-latent MLA (DeepSeek-V3/R1 `P=64`), Hybrid Linear/Recurrent + Full Attention (Qwen4 GDN+QSA+PLE, Mamba2, Jamba, Nemotron-H), Looped Sliding-Window + Full Attention (Inkling-2-Mini, Gemma-3 w/ logit softcap & SWA), Multimodal VLMs, NVFP4/FP8/GGUF quants, and future Multi-GPU Tensor Parallelism (`TP > 1`). *(Cross-attention Encoder-Decoder models like T5/Whisper are explicitly out of scope.)*

---

## 1. Executive Summary & Design Laws

This specification upgrades `seppia` from the fastest single-stream (`B = 1`) local/agent LLM engine into a **best-in-class multi-tenant cloud-GPU OpenRouter provider** without sacrificing `B = 1` speed or maintaining dual parallel worlds.

### Five Non-Negotiable Engineering Laws
1. **Zero-Regression `B = 1` Law:** At `concurrency = 1`, `seppia` runs the exact `B = 1` CUDA Graph + speculative decoding (`DFlash2` / `MTP` / `DSpark` / wide 127-token suffix) with **`[-0.5%, +0.0%]`** latency delta vs. pre-batch `main`. At `--max-batch 1`, VRAM overhead is **`0 B`** (`<= 2 MiB` delta).
2. **One Unified Paged KV World (Rewrite, Never Wrap):** Zero dual contiguous-vs-paged KV layouts and zero cross-layout KV repacking. Every batched-capable model uses **one unified paged KV layout** for all `B >= 1` (`max_slots = 1` when `--max-batch 1`), so transitioning `B = 1 ↔ B = 2..32` is an **`O(1)` metadata switch (`< 100 us`)** on the exact same physical pages.
3. **100% Model-Agnostic Core (`core/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> tier/ -> engine/ -> serve/ -> cli/`):** Zero family names (`qwen4`, `inkling2`, `gdn`, `ple`, `qsa`, `moe_cache`) in `models/common/`, `engine/`, `serve/`, or `cli/`. Every model family plugs in via ONE flat POD `BatchSpec` + `BranchMode::{any_page, checkpointed}` contract.
4. **Synchronous Step Loop First (Zero XGrammar Causality Bugs, Zero Phantom-Token Corruption):** v1 executes a clean synchronous step loop (`H2D < 4 KiB BatchMeta` → `cudaGraphLaunch` → `sync_download(sampled_tokens)` → push tokens + `XGrammar::try_accept()` + admit/retire). This guarantees **0 phantom tokens**, **0 off-by-one billing bugs**, **0 post-EOS GDN/KV corruption**, and exact XGrammar causality. Device-relay overlap is deferred strictly until `nsys` proves host gaps `> 50 us` on unconstrained batches.
5. **Cryptographic & Exact-Equality Multi-Tenant Isolation:** Never trust a 64-bit hash alone across tenants. Every Radix prefix match (L1 VRAM, L2 Host RAM, L3 NVMe) verifies **exact token-ID equality**, **256-bit cryptographic image digests** (preventing `<|image_pad|>` cross-tenant vision poisoning), **`tenant_ns`**, and a complete **runtime/LoRA/KV/state fingerprint**.

---

## 2. Competitor Audit & OpenRouter Cloud Economics

### 2.1 Competitor Matrix (What We Adopt vs. What We Reject)

| Engine | Best Idea Adopted | Trap Explicitly Rejected |
| :--- | :--- | :--- |
| **vLLM V1** | Unified page manager; block-aligned hybrid recurrent checkpointing (`--mamba-cache-mode align`); LIFO victim preemption on KV exhaustion; CUDA Graph batch buckets (`1, 2, 4, 8, 16, 32`). | Multi-flag OOM footguns (`--gpu-memory-utilization` + manual graph sizing colliding); Python scheduling overhead (`~62–65%` effective DRAM SOL on H100/H200). |
| **SGLang** | **RadixAttention** LRU prefix tree sharing KV pages across concurrent tenants with refcounting & Copy-on-Write; separate active vs. branch-point recurrent checkpoint pool (`extra_buffer`). | Exposing internal cache-strategy flags (`--mamba-radix-cache-strategy`, manual `--cuda-graph-bs` lists) to operators. |
| **llama.cpp (`llama-server`)** | Dead-simple single-GPU `auto` UX; clean slot observability. | Static per-slot context partitioning waste and slot-local-only prefix reuse. |
| **TensorRT-LLM / FlashInfer** | Split-KV `BatchDecodeWithPagedKVCache`; static-address device `BatchMeta` updated by 1 tiny async H2D memcpy before `cudaGraphLaunch` (**zero graph recapture** as slots join/leave/grow); batch-size MoE/dense GEMM cutovers. | Build-time static max-batch engines that cannot adapt to VRAM or KV format dynamically. |

### 2.2 Cloud GPU Unit Economics (`Qwen4-35B-A3B` Official FP8 `35 GB`, `L = 4096`)

Assumptions: **70% average fleet utilization** (100% peak floor in second figure). Dedicated cloud rates: **RTX PRO 6000 Blackwell `$2.00/hr`** (market `$1.55–$2.69/hr`, 96 GiB GDDR7, `1,595 GB/s`, `seppia` sustains `~82%` SOL = `1,310 GB/s`), **H100 SXM `$3.50/hr`** (80 GiB, `vLLM` `~63%` SOL = `2,100 GB/s`), **H200 SXM `$6.00/hr`** (141 GiB, `vLLM` `~63%` SOL = `3,000 GB/s`).

#### A. RTX PRO 6000 Blackwell (`$2.00/hr`, 96 GiB) — Official FP8 & Quantized Scaling
| Batch `B` | Unique Experts / Layer | Official FP8 Per-User `tok/s` | Official FP8 ITL | Official FP8 Aggregate `tok/s` | FP8 `$/1M` Out (70% / 100%) | `UD-IQ4_XS` Per-User / Agg `tok/s` | `IQ4_XS` `$/1M` Out (70%) | OpenRouter Tier |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | 8 | `335` (`605–940` DF2) | `3.0 ms` | `335` (`940` DF2) | `$2.37` / `$1.66` | `334` (`1,150` DF2) | `$2.37` | Hero single-stream speed |
| **2** | 15 | `235` | `4.3 ms` | `470` | `$1.69` / `$1.18` | `330 / 660` | `$1.20` | Ultra-low-latency |
| **4** ★ | 28 | **`175`** | **`5.7 ms`** | **`700`** | **`$1.13` / `$0.79`** | `265 / 1,060` | `$0.75` | **Sweet-Spot Floor** |
| **8** ★ | 52 | **`113`** | **`8.8 ms`** | **`905`** | **`$0.88` / `$0.61`** | `175 / 1,400` | `$0.57` | **Sweet-Spot Peak** |
| **16** ★ | 90 | **`73`** | **`13.7 ms`** | **`1,170`** | **`$0.68` / `$0.47`** | `115 / 1,840` | `$0.43` | **Sweet-Spot Ceiling** |
| **32** | 145 | `47` | `21.3 ms` | `1,500` | `$0.53` / `$0.37` | `74 / 2,370` | `$0.33` | High-margin bulk |

#### B. Head-to-Head vs. H100 SXM & H200 SXM (`vLLM V1`) — Official FP8
| Batch `B` | **PRO 6000 (`seppia`, `$2.00/hr`, 96 GiB)** | **H100 SXM (`vLLM`, `$3.50/hr`, 80 GiB)** | **H200 SXM (`vLLM`, `$6.00/hr`, 141 GiB)** | **PRO 6000 Cost Advantage** |
|---:|---|---|---|---:|
| **`B = 8`** | `113 tok/s` · **`$0.88/M`** | `165 tok/s` · `$1.05/M` | `225 tok/s` · `$1.32/M` | **`-16%` vs H100 · `-33%` vs H200** (+16 GiB KV vs H100) |
| **`B = 16`** | `73 tok/s` · **`$0.68/M`** | `108 tok/s` · `$0.80/M` | `150 tok/s` · `$0.99/M` | **`-15%` vs H100 · `-31%` vs H200** |
| **`B = 32`** | `47 tok/s` · **`$0.53/M`** | `70 tok/s` · `$0.62/M` | `98 tok/s` · `$0.76/M` | **`-15%` vs H100 · `-30%` vs H200** |

#### C. 24 GiB Local/Prosumer GPUs (RTX 4090 `sm_89` / RTX 3090 `sm_86`)
| GPU & Config | Free VRAM Post-Weights | Auto `max_batch` | `B = 1` Plain | `B = 4` Per-User / Agg | `B = 8` Per-User / Agg |
| :--- | :--- |---:|---:|---:|---:|
| 4090 · `UD-IQ4_XS` (`--embed-host`, `kv=seal2`) | `~3.8 GiB` (100% resident) | **`8`** | `~255` | `~170 / 680` | `~112 / 895` |
| 3090 · `UD-IQ4_XS` (`--embed-host`, `kv=seal2`) | `~3.8 GiB` (100% resident) | **`8`** | `~210` | `~145 / 580` | `~95 / 760` |
| 4090 · `UD-Q4_K_XL` (GPU MoE LRU active) | `~1.8 GiB` (host-spilled) | **`2–4`** *(LRU-capped)* | `~205` | `~95 / 380` | Auto-capped to prevent PCIe thrash |
| 4090 · `Inkling-2-Mini` (`int8` + `k8v4`) | `~6–8 GiB` | **`8`** (`1.3 GiB` rings) | `~208` | `~130 / 520` | `~88 / 705` |

### 2.3 Two Hardware Roofline Traps Solved in This Spec
1. **Recurrent-State L2 Spill at `B >= 2`:** On Qwen4, one slot's GDN+PLE+SealKV state is `63.1–70.6 MiB` (L2-resident at `B = 1`). At `B = 32`, `32 × 63.1 MiB × 2 (R+W) = 4.04 GB/step` (`15–25%` of total DRAM BW!). **Fix:** (a) enable portable `l2::load_f32x4_cs` / `l2::store_f32x4_cs` streaming-evict hints (`src/kernels/common/l2.cuh:341-427`, CUDA 12.8 & 13.4) for `B >= 2` so recurrent states never pollute L2 weight caches; (b) reserve generic `--recurrent-state auto|fp32|fp16|bf16` (keyed in `tier::Fingerprint`) as a post-v1 validation knob once long-context FP16/BF16 recurrent parity is proven.
2. **24 GiB MoE-Cache PCIe Thrashing:** When a model spills MoE experts to pinned host RAM, `U(B) > live_slots` causes PCIe miss storms. **Fix:** `BatchSpec::recommended_max_slots` lets the model report its exact residency-safe cap (`U(B) <= 0.75 * moe_cache_live_slots`) cleanly to `engine/` with zero family leaks (`perf::state().note("batch_capped_moe_cache", ...)`).

---

## 3. The 3-Tier Hierarchical Prompt Cache (Our OpenRouter Superpower)

On OpenRouter, agentic traffic (Claude Code, OpenCode, Cline, Cursor, Roo, Codex) sends 8K–128K prefixes with 85–99% overlap across turns and concurrent tool subagents. Combining **SealKV (`2.4–5.8 MiB / 1K tok`)** with a **3-tier hierarchical prefix cache** gives a single 96 GiB RTX PRO 6000 **2.5×–4× more L1 VRAM cache capacity than vLLM/SGLang in FP8 KV**, turning cached input tokens into `< 25 ms` TTFT and near-100% gross margin.

### 3.1 Three-Tier Capacity & Latency Hierarchy (1× RTX PRO 6000, `56 GiB` Free VRAM + `128 GiB` Host RAM + `2 TB` NVMe)

| Tier | Backing Store | Capacity (`Qwen4` `fp8` KV) | Capacity (`Qwen4` `seal4` KV) | Capacity (`Qwen4` `seal2` KV) | Restore Latency (`16K` Prefix) | Restore Latency (`64K` Prefix) |
| :--- | :--- |---:|---:|---:|---:|---:|
| **L1 — Hot VRAM** | Paged `KvPool` RadixTree (`src/engine/kv_pool.{h,cpp}`) | **`~5.1M` tokens** | **`~8.8M` tokens** | **`~15.1M` tokens** | **`< 0.1 ms`** (`0`-copy KV + `0.04 ms` D2D state) | **`< 0.1 ms`** |
| **L2 — Warm Host RAM** | `tier::HostRam` (pinned 2 MiB hugepages, bulk DMA via device bounce buffer) | `~12M` tokens (`128 GiB`) | `~21M` tokens | `~36M` tokens | **`~7 ms`** (PCIe Gen4/5 H2D) | **`~28 ms`** |
| **L3 — Cold Direct-IO NVMe** | `tier::Disk` (`os::MappedFile::read_direct` / `DirectWriter`, zero page-cache bloat) | `~180M` tokens (`2 TB`) | `~320M` tokens | `~550M` tokens | **`~25 ms`** (`~6.5 GB/s` NVMe) | **`~95 ms`** |
| *Cold Uncached Prefill* | *GPU Compute (`~30–40K tok/s` FP8 TC)* | *—* | *—* | *—* | *`~450 ms`* | *`~1,850 ms`* |

### 3.2 Exact RadixTree Data Model, Bulk Paged L2/L3 Transfer & Multi-Tenant Security

`KvPool` lives in **`src/engine/kv_pool.{h,cpp}`** (`seppia_engine_host`, 100% pure CPU, zero CUDA headers, zero model-family includes — preserving `models/common/ + tier/ -> engine/`).

#### A. `PageKey` & Anti-Collision / Anti-Poisoning Verification
Every committed full page of length `P = BatchSpec::page_tokens` (`16` for GQA/SealKV/QSA, `64` for FlashMLA) stores:
```cpp
struct PageKey {
    uint64_t chain_hash = 0;       // fast hash-table lookup index ONLY (never trusted alone!)
    uint64_t image_digest[4] = {}; // 256-bit SHA-256/BLAKE3 digest of any image spanning this page (0 for text)
    bool has_image = false;
    uint32_t tenant_ns = 0;        // 0 = global shared; non-zero = isolated tenant namespace hash
    std::vector<int32_t> tokens;   // exact token IDs (64 B for P=16 -> ~4 MiB RAM per 1M cached tokens)
};
```
**Security & Correctness Invariants:**
1. **`splitmix64` is an index, NEVER an authority:** Every Radix lookup verifies **exact `tokens` equality**, **exact `image_digest[4]` equality**, and **exact `tenant_ns` equality**. A forged `splitmix64` inverse collision yields `0` reuse.
2. **Multimodal Vision Isolation:** Vision prompts repeat identical placeholder token IDs (`<|image_pad|>` or negative IDs in `src/engine/live.cpp:140-154`). `image_digest[4]` hashes `(decoded_rgb_bytes, width, height, patch_grid)` with SHA-256/BLAKE3 for every page overlapping a `PromptImage`. Two tenants sending different images of identical dimensions NEVER share vision KV pages!
3. **Always Leave `>= 1` Unmatched Final Token (`match_prefix <= prompt.size() - 1`):** Eliminates `1 MiB/slot` `ckpt_logits` storage completely and guarantees every request runs at least the final token through prefill to produce fresh logits for token 0 — unifying `BranchMode::any_page` and `BranchMode::checkpointed`!
4. **Global Runtime Fingerprint & L2/L3 `tier::Store` Paged Serialization:**
   - Bump `tier::Fingerprint::layout_version = 4` (adding `kv_page_tokens` and `recurrent_state_dtype`) + `tier::disk::k_version` so old contiguous `.kv` files are cleanly rejected (`tier_restore_meta_reject`).
   - Add `uint32_t tenant_ns` and `image_digests` to `tier::Entry` so `--cache-isolation tenant` and vision isolation hold across L2/L3 restores too!
   - **Zero DMA Fanout (`pack_pages` / `unpack_pages`):** Replace contiguous `park_{read,write}_spans(int tokens)` (`model.h:177-178`) with GPU gather/scatter `pack_pages(page_ids, ckpt_slot, stage_dev, ...)` / `unpack_pages(...)` through a fixed **16–32 MiB device bounce buffer** on `aux_stream` — turning `~131K` fragmented `cudaMemcpyAsync` calls into **1–4 bulk DMAs** while keeping `tier::Store` 100% opaque-blob & model-agnostic!
   - Index L2/L3 `tier_store_id`s directly on `KvPool` Radix nodes instead of `O(N * L)` linear scanning in `tier::prefix.h`.
5. **Tenant Isolation Mode (`--cache-isolation global|tenant|off`, default `global`):**
   - `global` (OpenRouter default): shares verified exact-match prefixes across requests.
   - `tenant`: scopes `tenant_ns` from request header (`X-Seppia-Cache-Namespace` or API key hash) across L1, L2, and L3.
   - `off`: disables cross-request prefix reuse (for random-prompt benchmarking or strict compliance).

#### B. Hybrid Recurrent / SWA / SealKV Branch-Point Checkpointing Invariant
Unifying **all** decoder-only & VLM architectures under ONE `BranchMode` enum:
- **`BranchMode::any_page`** (pure Dense / pure MoE / MLA with unsealed `bf16`/`fp8`/`k8v4` KV): Pages are strictly append-only and immutable once full. **Any** page boundary `k * P` is a valid zero-copy prefix branch point (`bytes_per_slot_state == 0`, `bytes_per_checkpoint == 0`).
- **`BranchMode::checkpointed`** (Qwen4 GDN+PLE+QSA, Inkling-2 sliding rings+convs, Mamba2/Jamba/Nemotron-H, Gemma-3 SWA, **OR any model using SealKV** because SealKV keeps BF16 `kv_sink[0..128)` + unsealed rolling tail `kv_win[L-240..L)` per slot!):
  - Every active slot owns its private mutable slot state (`bytes_per_slot_state`: `63.1 MiB` Qwen4 FP8 KV, `70.6 MiB` Qwen4 SealKV including `7.5 MiB` `kv_sink + kv_win`, `163.5 MiB` Inkling-2).
  - Reserve `checkpoint_slots` VRAM branch-checkpoint slots (default `min(8, max_batch)` when VRAM permits; `0` if tight, spilling directly to L2 `tier::HostRam`).
  - **Atomic Checkpoint Payload:** `copy_slot(SlotRef{ckpt_id, SlotKind::checkpoint}, SlotRef{slot_id, SlotKind::active})` snapshots ALL mutable per-slot state atomically (`{gdn_rec, gdn_conv, ple_conv, ple_prev, qsa_k_tail, kv_sink, kv_win}` on Qwen4; `{k_ring, v_ring, ring_pos, conv_*, kv_sink, kv_win}` on Inkling-2).
  - **Strict Match Rule:** When `branch_mode == BranchMode::checkpointed`, `KvPool::match_prefix()` advances through matching KV pages and returns the **deepest node (`<= prompt.size() - 1`) holding a valid L1 `checkpoint_slot` OR L2/L3 `tier_store_id`**.
  - **Automatic Breakpoint Policy (Zero User Effort + Explicit `cache_control`):**
    1. Explicit Anthropic / OpenAI `cache_control: {"type": "ephemeral"}` boundaries (`<= 4` per request, computed in `serve/` by rendering prefix slices `messages[0..i]` through `ChatFormat::render` into `Prompt::checkpoint_splits`, snapped to `align_down(bp, P)` during chunked prefill!).
    2. Automatic `system + tools` boundary (`rendered.gen_prompt_tokens` split, `serve/openai.cpp:646`).
    3. End of every prefill `>= min_park_tokens` (turn boundary for multi-turn coding agents).
    4. Periodic checkpoints every `4096` tokens on long cold prefills (superseded intermediate checkpoints on the same branch are LRU-deprioritized first).
  - **L1 → L2 Async Demotion:** When an L1 `checkpoint_slot` is evicted by LRU, asynchronously pack its checkpoint + unparked pages to L2 `tier::HostRam` (and L3 `tier::Disk` if `--kv-disk` is set) via `aux_stream` if RAM headroom permits.

### 3.3 Exact OpenAI / Anthropic / OpenRouter `cached_tokens` Billing & Sticky Routing

1. **Fix Existing Anthropic Double-Billing Bug — BOTH Non-Streaming AND Streaming (`src/serve/anthropic.cpp`, `src/serve/chat.cpp:403-408`):**
   - Today `src/serve/chat.cpp:403-408` constructs `AnthropicSseWriter` and immediately emits `message_start` with `input_tokens = full prompt_ids.size()` BEFORE prefill finishes, double-billing cached tokens on every streaming Anthropic/OpenRouter request!
   - **Exact Fix:** Defer `AnthropicSseWriter`'s `message_start` frame until `on_prefill(reused_tokens, cache_created_tokens)` fires (while keeping `: keep-alive\n\n` heartbeats active during prefill and preventing bogus `message_start` on prefill abort!).
   - **Exact Billing Formulas (Enforced by CPU Protocol Tests):**
     - **Anthropic `/v1/messages` (both `message_start` & non-streaming JSON):**
       - `cache_read_input_tokens = stats.reused_tokens`
       - `cache_creation_input_tokens = stats.cache_created_tokens`
       - `input_tokens = stats.prompt_tokens - stats.reused_tokens - stats.cache_created_tokens` (strict invariant: `input + cache_read + cache_creation == prompt_tokens`!)
     - **OpenAI `/v1/chat/completions` & `/v1/responses`:**
       - `prompt_tokens = stats.prompt_tokens`
       - `prompt_tokens_details.cached_tokens = stats.reused_tokens` (already wired in `openai.cpp:246` & `responses.cpp:193,561`)
       - `completion_tokens = stats.generated_tokens` (exact committed tokens emitted to client)
       - Reject unsupported `best_of != 1` with HTTP `400` in `openai.cpp`.
2. **Multi-Replica Sticky Prefix-Hash Routing Hint:**
   - Optional response header `X-Seppia-Prefix-Hash: <16-hex-of-first-256-tok>` + `seppia_prefix_cache_hit_ratio` in `/metrics`, enabling stateless prefix-affinity routing across multi-GPU cloud replicas behind NGINX/Envoy/Modal without code coupling in `seppia`.

---

## 4. Model-Agnostic Architecture & Seppia-Native Seams

### 4.1 Strict Acyclic Layer Ownership (`seppia_engine_host` & `cpu-tests` Stay 100% CUDA-Free!)

```text
core/ -> gpu/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> tier/ -> engine/ -> serve/ -> cli/
```

| File / Target | CUDA-Free? | Responsibility (Single Source of Truth) |
| :--- | :---: | :--- |
| `src/models/common/batch.h` (`seppia_models_common_host`) | **YES** | Pure C++20 POD descriptors (`BranchMode`, `SlotKind`, `SlotRef`, `BatchSpec`, `SlotInput`, `SlotSampling`, `BatchRequest`, `BatchResult`). Zero family names, zero virtuals. |
| `src/models/common/model.h` (`seppia_models_common_host`) | **YES** | Minimal additive `ModelRuntime` batched hooks (6 default-safe methods + extended `PrefillRequest`/`reset_state`). |
| `src/engine/kv_pool.{h,cpp}` (`seppia_engine_host`) | **YES** | Logical page allocator (**min-heap lowest-`page_id` free list** for VMM shrink safety!), RadixTree w/ exact `PageKey` + image-digest verification, CoW refcounts, L2/L3 `tier_store_id` index, branch-checkpoint tracking, LIFO preemption planner. **Replaces & deletes `src/engine/session.{h,cpp}`!** |
| `src/engine/scheduler.{h,cpp}` (`seppia_engine_host`) | **YES** | Thin concurrent admission/queue/cancellation/graceful-drain/stats coordinator over `Engine&` (`SchedulerStats::running` changed from `bool` → `int`, limit `max_batch + max_queue_`, dispatches up to `max_batch` concurrent calls into thread-safe `Engine::generate(...)`). **`FakeEngine` & all `serve/` CPU tests keep working untouched!** |
| `src/engine/batch_runner.{h,cpp}` & `live.cpp` (`seppia_engine`) | CUDA | Owns the synchronous continuous-batching GPU worker loop inside `LiveEngine`, making `Engine::generate(...)` thread-safe & concurrently callable. Drives `KvPool`, chunked prefill (`compute_logits = false` on non-final chunks), `tier::Store` bulk pack/unpack, round-by-round `B = 1` spec on `slot 0`, and `cuda::try_pin()` host staging. |
| `src/serve/metrics.{h,cpp}` (`seppia_serve`) | **YES** | ~60-LOC stateless Prometheus `text/plain; version=0.0.4` formatter over existing `LiveStats` + `SchedulerStats` + `KvPoolStats`. Zero parallel counter framework. |

### 4.2 Exact Seppia-Native Model-Agnostic Contracts (`src/models/common/batch.h` & `model.h`)

Zero family leaks (`ple_prev`, `any_sparse_qsa`, `pruned_top_k`, `gdn` all live strictly inside `src/models/qwen4/`!). Every POD matches Seppia's naming style (`kv::Spec`, `PrefillRequest`, `PrefillResult`, `checkpoint_bytes()`), uses `uint8_t` lowercase enums, declaration-order designated initializers (MSVC `/W4`), and `static_assert(std::is_trivially_copyable_v<...>)`:

```cpp
// src/models/common/batch.h (NVCC-free C++20 POD, zero family identifiers)
namespace seppia::models {

enum class BranchMode : uint8_t {
    any_page = 0,      // Pure Dense / MoE / MLA w/ unsealed KV: branch at any page boundary
    checkpointed = 1,  // Hybrid GDN/Mamba/SWA/Convs/PLE or SealKV: branch requires saved checkpoint slot
};

enum class SlotKind : uint8_t {
    active = 0,
    checkpoint = 1,
};

struct SlotRef {
    int32_t id = -1;
    SlotKind kind = SlotKind::active;
};
static_assert(std::is_trivially_copyable_v<SlotRef>);

struct BatchSpec {
    bool supports_batching = false;
    BranchMode branch_mode = BranchMode::any_page;
    int page_tokens = 16;                 // 16 for GQA/SealKV/QSA; 64 for FlashMLA
    int min_prefix_align_tokens = 16;     // >= page_tokens
    int max_slots = 1;                    // hard kernel/runtime cap (<= 32 in v1)
    int recommended_max_slots = 1;        // VRAM + MoE-cache residency-safe auto cap
    int kv_page_capacity = 0;             // max reserved virtual KV pages
    int mapped_kv_pages = 0;              // currently mapped physical KV pages
    int checkpoint_slots = 0;             // VRAM branch-point checkpoint slots
    std::size_t bytes_per_kv_page = 0;    // exact per-rank VRAM summed across ALL paged layers (GQA/MLA/QSA)
    std::size_t bytes_per_slot_state = 0; // exact per-rank VRAM per active slot (0 for pure Transformer)
    std::size_t bytes_per_checkpoint = 0; // exact per-rank VRAM per branch checkpoint
};
static_assert(std::is_trivially_copyable_v<BatchSpec>);
static_assert(!std::is_polymorphic_v<BatchSpec>);

struct SlotInput {
    int32_t slot_id = -1;       // -1 = graph bucket padding slot (1-instr early exit)
    int32_t token_id = 0;       // input token for this decode step
    int32_t seq_len = 0;        // logical sequence length INCLUDING this token (0 for padding)
    int32_t new_page_id = -1;   // >= 0 patches dev_slot_block_tables[slot_id][new_page_idx] in-graph
    int32_t new_page_idx = -1;
};
static_assert(std::is_trivially_copyable_v<SlotInput>);
static_assert(!std::is_polymorphic_v<SlotInput>);

struct SlotSampling {
    kernels::head::SamplingParams params{};   // temp, top_k, top_p, min_p, softcap (Gemma-2/3 native!)
    kernels::head::PenaltyParams penalties{}; // repeat/presence/frequency penalties
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;                 // strictly (slot_seed, slot_step) — batch-position independent!
    int32_t forced_token = -1;
    int32_t logprobs_top_k = 0;
    bool has_bitmask = false;
    bool has_modifiers = false;               // penalties or logit_bias active on this slot
};
static_assert(std::is_trivially_copyable_v<SlotSampling>);
static_assert(!std::is_polymorphic_v<SlotSampling>);

struct BatchRequest {
    int bucket_size = 1;                             // graph bucket in {1, 2, 4, 8, 16, 32}
    int active_slots = 0;                            // <= bucket_size
    std::span<const SlotInput> slots{};              // len == bucket_size
    std::span<const SlotSampling> sampling{};        // len == bucket_size
    const uint32_t* bitmasks_host = nullptr;         // packed [active_slots * bitmask_stride_words] or nullptr
    int bitmask_stride_words = 0;
    bool allow_graph = true;
};

struct BatchResult {
    std::span<const int32_t> sampled_tokens{};       // len == active_slots
    std::span<const TokenLogprob> logprobs{};        // optional per-slot logprob captures
};

}  // namespace seppia::models
```

#### Minimal Additive `ModelRuntime` Seam (`src/models/common/model.h`)
Extend existing `PrefillRequest` (adding `int slot_id = 0; std::span<const int32_t> page_ids{}; int total_seq_len = 0; bool compute_logits = true;`) and `reset_state(int slot_id = 0)`, and add ONLY **6 default-safe virtuals** (zero two-bool traps!):
```cpp
virtual BatchSpec batch_spec() const noexcept { return {}; }
virtual void init_batch_pool(int /*max_slots*/, int /*kv_pages*/, int /*checkpoint_slots*/) {}
virtual void set_slot_pages(int /*slot_id*/, std::span<const int32_t> /*page_ids*/) {} // outside graph
virtual void set_slot_modifiers(int /*slot_id*/, std::span<const std::pair<int32_t, float>> /*logit_bias*/,
                                std::span<const int32_t> /*history_tokens*/, int /*repeat_last_n*/) {}
virtual void copy_slot(SlotRef /*dst*/, SlotRef /*src*/) {}
virtual BatchResult step_batch(const BatchRequest& /*req*/) {
    throw std::logic_error("ModelRuntime: batched decode unsupported");
}
// Bulk paged L2/L3 pack/unpack via fixed 16-32 MiB device bounce buffer on aux_stream:
virtual std::size_t pack_pages(std::span<const int32_t> /*page_ids*/, int /*checkpoint_slot*/,
                               void* /*stage_dev*/, std::size_t /*stage_bytes*/,
                               std::size_t /*byte_offset*/, Stream /*aux*/) { return 0; }
virtual void unpack_pages(std::span<const int32_t> /*page_ids*/, int /*checkpoint_slot*/,
                          const void* /*stage_dev*/, std::size_t /*chunk_bytes*/,
                          std::size_t /*byte_offset*/, Stream /*aux*/) {}
```
- **Per-Layer Heterogeneous Architectures (Gemma-3 / DeepSeek-V3 MLA / Inkling-2):** Per-layer heterogeneous head counts/dims and compressed-latent MLA (`page_tokens = 64`) are hidden inside `ModelRuntime` behind one logical `page_tokens` + summed `bytes_per_kv_page`. Fixed-window SWA layers (`W <= 4K`, e.g. Gemma-3 `W=1024`, Mistral, Inkling-2) store per-slot ring buffers inside `bytes_per_slot_state` under `BranchMode::checkpointed` (zero multi-group `KvPool` complexity in v1; revisit multi-group `KVCacheGroup` only if a model ships `W >= 8K`).
- **One Shared `models::BatchedSampler`:** `step_batch` runs forward + delegates sampling on the same stream to ONE shared model-agnostic `models::BatchedSampler` in `src/models/common/` + parameterized `src/kernels/head/` (preserving zero-copy `pruned_unembed` inside graphs for `B <= 8` homogeneous greedy/top-k without duplicating sampling per family!).

---

## 5. CUDA Safety, VMM Elasticity, Scratch Sizing & Graph Correctness

1. **Unified Paged KV + Min-Heap VMM `--kv-grow` Safety:**
   - `KvPool` tracks `reserved_max_pages` (VA reserved upfront so CUDA Graph base pointers never move!) vs. `mapped_pages` (physically mapped in 512-page = `8K`-token slabs).
   - Free page allocator uses a **min-heap (lowest `page_id` first)** so high pages drain naturally; `shrink_kv_mapped()` may ONLY unmap down to `align_up(highest_live_page_id + 1, grow_step_pages)`.
   - **Mandatory Drain Barrier:** Call `cuda::sync_setup(stream_)` BEFORE any VMM grow/shrink, `set_moe_cache_slots()`, or `GraphCache` eviction/clear (also fixes latent `qwen4.cpp:1098` bug where `shrink_kv_mapped()` forgot `wide_graphs_.clear()`!).
   - **`!cuda::vmm_supported()` Fallback:** Pin `mapped_pages = reserved_max_pages` upfront at init and disable dynamic grow/shrink.
2. **In-Graph Block-Table Patching & Complete `BatchGraphKey`:**
   - `dev_slot_block_tables[max_slots][max_pages]` lives persistently on device (`set_slot_pages` runs strictly outside graph capture/replay on admit/prefix-hit).
   - **First node inside every captured batch graph:** 1-CTA `patch_block_tables<<<1, B>>>(dev_batch_meta, dev_slot_block_tables)` (`if (slot_id >= 0 && new_page_id >= 0) table[slot_id][new_page_idx] = new_page_id;`), so the host performs strictly **ONE `< 4 KiB` async H2D `BatchMeta` upload** before `cudaGraphLaunch`!
   - Buckets capped at **`{1, 2, 4, 8, 16, 32}`**; `GraphCache` capacity `>= 64` (draining `stream_` before `cudaGraphExecDestroy` on any eviction).
   - Complete `BatchGraphKey` (`operator==` defaulted, zero `memcmp`): `{bucket_b, sparse_mode, head_mode, pruned_top_k, has_bitmask, has_modifiers, has_logprobs, moe_cache_active, stream_evict_state, use_uva_table}`.
3. **Single-Source `nn::Ctx::measure()` + 64-Bit Page Stride Math:**
   - Measure `decode_scratch` strictly via `nn::Ctx::measure()` across **every enabled bucket `{1, 2, 4, ..., max_batch}` × `{sparse_mode}` × `{head_mode}`** (accounting for `B >= 9` MoE `route + wgemm`, `B >= 16` cuBLASLt FP8 TC, and `fixed_io_arena` logits/bitmasks/penalties for `B <= max_batch`).
   - Keep all `aux_stream`-touched scratch in an outer `nn::Ctx::Scope` outliving `join_event.wait(main_stream)`.
   - Promote ALL paged KV byte offsets to `int64_t` / `std::size_t` before multiplication (`static_cast<int64_t>(phys_page) * page_stride_bytes`) — prevents 32-bit overflow across 40–60 GiB KV pools on 96 GiB RTX PRO 6000!
4. **PDL, Padding-Slot (`slot_id == -1`) & Portability Safety:**
   - Every batched kernel checks `if (slot_id < 0) return;` AFTER `pdl_wait_fenced()` and ensures `pdl_launch_dependents()` still fires even if CTA 0 is a padding slot.
   - Guard all pinned host staging (`BatchMeta`, `bitmasks`, `sampled_tokens`) with `cuda::try_pin()` + `os::has_ram_headroom()` (`perf::state().note("batch_meta_pageable", ...)` fallback — passes `perf_lint.py` `unbounded-pin`).
   - Zero nested generic-lambda `constexpr` captures (Windows MSVC `/W4` + CUDA 12.8 clean).
5. **Centralized Kernel Cutovers & Exact 3 Kernel Deltas:**
   - Reuse 100% of existing dense (`gemv_bf16`, `s8tc`, `R3A` MMA `small_gemm_hc_mix`, `R5` `blas::fp8_gemm` lowered to `m >= 16`, `blas::int8_gemm`), MoE (`R4A` `moe::up/down` `B <= 8`, `R3B` `nn::MoE::prefill()` `route + wgemm` `B >= 9`), norm, and RoPE (`pos_stride = 1`) kernels — cutovers centralized in `nn::Linear` / `nn::MoE` via `gpu::Facts`.
   - **Delta 1 — Batched Paged Attention (`src/kernels/attn/gqa_decode_paged.cu`, `decode_paged.cu`):** Reuses `GqaKvTag`/`SealCodec` & `kv_codec.cuh` (`bf16`/`fp8`/`k8v4`/`seal4`/`seal42`/`seal3`/`seal2`), adaptive split-KV grid `(B, kv_heads * q_groups, splits)`, plus `block_table` read/write in `gqa_prefill`.
   - **Delta 2 — Batched Multi-Slot Recurrent/SWA/PLE (`src/kernels/gdn/{conv1d,recurrent}.cu`, `qwen4/kernels.cu`):** Grid `.z = B`, `int64_t` slot strides, same CTA register tile as `m=1` (`0` spills), `l2::load/store_f32x4_cs` at `B >= 2`; per-slot `rope_pos_delta` & `ple_prev` maintained privately inside `qwen4::State` (persisted across prefill chunks!).
   - **Delta 3 — Parameterized Heterogeneous `kernels::head` Sampling (`src/kernels/head/`):** Extend existing `head` kernels (`k_fast_max_rows = 8 → 32`, per-row `SlotSampling*`, `softcap`, `logit_bias`, `penalties` auto-updated in-graph on sampled tokens, `bitmasks`, `logprobs`, `forced_token`), strict per-slot `NaN`/`±Inf`/all-zero-bitmask isolation, and `(slot_seed, slot_step)` RNG independence.

---

## 6. SLO-Aware Scheduling, `B=1` Spec Page Handoff, Preemption & Cloud Ops

### 6.1 Synchronous Continuous Batching Loop (`LiveEngine` + `KvPool`)
1. **Seamless `B = 1` Speculative Decode ↔ `B > 1` Batched Decode (Exact Page & Drafter Rules):**
   - When `active_slots == 1 && waiting_empty && !prefilling && slot.drafter_synced`: `BatchRunner` drives `B = 1` speculative decode **one round at a time** (or via round-boundary `SpecPageHook`):
     1. Before each round, reserve `ceil_div((pos % P) + max_verify_m, P)` mutable tail pages in `KvPool` (`refcount == 1`, unsealed) and patch `dev_slot_block_tables[0]`.
     2. Run 1 verify round (`DFlash2`/`MTP` up to `m=8` or wide-suffix up to `m=128`), committing `keep_acc + 1` tokens.
     3. Seal any newly completed full `P`-token pages into RadixTree, free any excess over-allocated tail pages beyond `ceil_div(new_len, P)`, and check `std::atomic<bool> peer_waiting_`.
   - **Drafter Desync Guard (`bool drafter_synced`):** Any slot that steps in `B >= 2` sets `drafter_synced = false` (its `DFlash2`/`MTP` sliding KV ring missed `B >= 2` tokens) and never re-enters neural `DFlash2`/`MTP` if load later drops back to `B = 1` (stateless wide-suffix drafting remains safe; fresh `B = 1` requests prefilling with taps start with `drafter_synced = true`).
2. **Decode-Priority + SLO-Capped Chunked Prefill (Driven by `BatchRunner`, Reusing `--prefill-chunk`!):**
   - `BatchRunner` drives `prefill()` chunk-by-chunk (`<= min(prefill_chunk, 1024)` when `B_dec >= 4`, snapping chunk ends to `align_down(checkpoint_split, P)`):
     - Non-final chunks pass `compute_logits = false` (zero wasted `lm_head` GEMM!), slice `PromptImage` spans to `[start_pos, start_pos + n)`, persist per-slot `rope_pos_delta`, and call `copy_slot(ckpt, active)` right at `cache_control`/system/4K breakpoints.
     - Final chunk passes `compute_logits = true`, then runs shared `BatchedSampler` for token 0.
     - Active decode slots ALWAYS run 1 batched step between prefill chunks (1:1 interleave; 1:2 under `B_dec >= 16`), guaranteeing **p99 ITL `<= 2.5×` steady-state decode ITL** (`<= 35–48 ms`) even during a 32K–224K cold prefill!
3. **All-or-Nothing Page Reservation, LIFO Preemption & Exact Resume Invariants:**
   - **Admission:** Requires `free_slots >= 1` AND `free_or_evictable_pages >= ceil_div(unmatched_prompt + 256, P)` AND `active_kv_ratio < 0.92`.
   - **Mid-decode page growth:** Before launching step `t`, call `KvPool::try_reserve_step(batch_needs)` atomically. On failure after LRU eviction, preempt the **newest** running slot (LIFO — **oldest running slot is NEVER preempted**, zero livelock!):
     - Optionally park its last block-aligned checkpoint to L2 `tier::HostRam`, free its private pages + `slot_id`, and push back to front of `waiting_`. Gate new admissions until `free_pages >= resume_watermark`.
   - **Preemption Resume Invariants (Exact Tenant Correctness & Billing):**
     1. Run `KvPool::match_prefix(prompt_ids + committed_generated_ids)` (reusing any surviving Radix pages for `any_page` or checkpoint for `checkpointed`, re-prefilling only the evicted/unsealed tail).
     2. Preserve its already-advanced `TokenConstraint` (**never** re-feed committed tokens into `try_accept()`!).
     3. Keep `rng_counter = committed_generated_ids.size()`, rebuild `PenaltyBuf` from `prompt_ids + committed_generated_ids`, and cap remaining generation to `max_new_tokens - committed_generated_ids.size()`.
     4. **Freeze initial billing `GenerateStats::{prompt_tokens, reused_tokens, cache_created_tokens}` from initial admission** — never charge tenants for internal preemption recompute!
   - **Per-Slot Error & Slow-Loris Isolation:** Validate prompts/images/grammars BEFORE slot acquisition. Bound `Job::tokens_` deque (`max_buffered_tokens = 512`): a stalled SSE reader (`TCP_USER_TIMEOUT = 15s`) cancels THAT job cleanly without growing RSS or stalling siblings.

### 6.2 Thread-Safe Telemetry, HTTP Pool, Graceful Drain & Prometheus `/metrics`
1. **Thread-Safe Telemetry (`src/core/perf.{h,cpp}`):** Ensure `perf::Gate` uses atomics / `notes_mu` (synced from `feat/tela-doctor-perf`, verified `cpu-tsan`-clean) and keep per-request metrics in a value-typed `RequestPerf` on each `Job` (`batch_max`, `batch_steps`, `batch_sum`, `kv_pages_peak`, `reused_tokens`, `cache_created_tokens`, `prefill_s`, `decode_s`, `ttft_s`, per-request notes like `kv_preempt`/`spec_bypass_batch`).
2. **`GrammarEngine` Concurrency (`src/text/grammar.cpp`):** Audit upstream XGrammar `CompileGrammar` thread safety; initialize via `std::call_once` and release the global mutex around parallel compilation if reentrant.
3. **`httplib::ThreadPool` & Keep-Alive Hardening (`src/serve/http.cpp`):** Replace hardcoded `ThreadPool(8, 1024)` with `ThreadPool(std::clamp(max_batch + max_queue + 16, 32, 256), 1024)`, plus `set_keep_alive_timeout(15)` and `set_read_timeout(30)`.
4. **`ServerPhase` & Zero-Downtime `SIGTERM` Drain (`src/core/os/`, `src/serve/http.cpp`):**
   - `enum class ServerPhase : uint8_t { loading, ready, draining, stopped };` (signal registration quarantined in `src/core/os/` for Windows MSVC; outer `try/catch` wrapping every `std::thread`).
   - `GET /health`: `200 {"status":"ok"}` (liveness).
   - `GET /ready`: `200` when `phase == ready && !saturated`, **`503`** when `draining` or saturated.
   - `SIGTERM`: flip `phase = draining` → `/ready` returns `503`, new `POST /v1/*` returns `503 Retry-After: 1`, active streaming slots finish cleanly up to `--shutdown-grace-s` (default `30`), then hard-close remaining sockets & tear down CUDA.
5. **Stateless Prometheus `GET /metrics` (`src/serve/metrics.{h,cpp}`, ~60 LOC, zero PII):** Aggregate gauges/counters/histograms only: `seppia_requests_running`, `seppia_requests_waiting`, `seppia_requests_rejected_total`, `seppia_batch_size_current`, `seppia_batch_size_max`, `seppia_kv_cache_usage_ratio`, `seppia_kv_cache_cached_ratio`, `seppia_prefix_cache_hits_tokens_total`, `seppia_prefix_cache_queries_tokens_total`, `seppia_tokens_prompt_total`, `seppia_tokens_generated_total`, `seppia_preemptions_total`, `seppia_ttft_seconds`, `seppia_itl_seconds`, `seppia_gpu_vram_used_bytes`, `seppia_gpu_vram_total_bytes`.

---

## 7. Minimal, Zero-Footgun CLI Surface

Reuses existing `--prefill-chunk` (zero duplicate `--max-batch-tokens`), `--max-queue` (auto-scaled to `max(16, 2 * max_batch)`), and existing `cached_tokens` / `503 Retry-After: 1` responses.

| Flag | Env Var | Default | Behavior |
| :--- | :--- | :--- | :--- |
| `--max-batch auto\|N` | `SEPPIA_MAX_BATCH` | `auto` | Max active concurrent sequences (`1..32`). `auto` sizes from free VRAM + `BatchSpec::recommended_max_slots` (`32` on PRO 6000 96 GiB, `8` on 4090/3090 24 GiB resident, `2–4` when MoE LRU spills, `1` on `< 12 GiB`). `--max-batch 1` = 0 extra VRAM. |
| `--cache-isolation global\|tenant\|off` *(adv)* | `SEPPIA_CACHE_ISOLATION` | `global` | Prefix cache sharing scope across L1/L2/L3 (`global` for OpenRouter, `tenant` for namespace isolation, `off` for random-input benchmarks). |
| `--shutdown-grace-s N` *(adv)* | `SEPPIA_SHUTDOWN_GRACE_S` | `30` | Graceful drain timeout on `SIGTERM` while `/ready` returns `503` and active streams finish. |
| `bench --concurrency LIST` | — | `1` | Multi-client concurrency sweep (e.g. `--concurrency 1,4,8,16,32`) + `--mixed-prefill` OpenRouter SLO profile reporting per-user `tok/s`, aggregate `tok/s`, p50/p95/p99 TTFT & ITL, prefix hit %, and `kv_pages` peak. |

*(Post-v1 opt-ins once empirically parity-validated: `--recurrent-state auto|fp32|fp16|bf16` and narrow `B = 2..4` batched speculative decode — explicitly excluded from v1.)*

---

## 8. Razor-Sharp 4-PR Implementation Roadmap (~3,300 Net LOC)

Every PR is independently mergeable, Windows MSVC `/W4` + Linux GCC `-Werror` + CUDA `12.8` & `13.4` clean, and passes `perf_lint.py --strict` + `style_scan.py . --include-tests --strict`.

| PR | Scope & Exact Files | Est. LOC | Mandatory Verification & Kill/Gate Criteria |
| :--- | :--- |---:|---|
| **PR 1: `KvPool` + RadixTree + Model-Agnostic Seam (100% CPU)** | `src/models/common/batch.h`, `src/models/common/model.h`, `src/engine/kv_pool.{h,cpp}`, `include/seppia/tier.h` (`layout_version = 4`, `tenant_ns`, `image_digests`), `CMakeLists.txt`, `tests/cpu/models/kv_pool.cpp`. | ~700 | `cpu-asan` + `cpu-tsan` **100% PASS**; `< 10 us` 32K radix lookup; **forced `splitmix64` inverse-collision test (`reused == 0`)**; **2-image identical-placeholder-ID isolation test (`0` cross-image reuse)**; **50K-op CoW/refcount/LIFO-preempt/min-heap-shrink fuzz (`0` leaks, `0` underflows, monotonic shrink)**; `match_prefix <= prompt.size() - 1` & `BranchMode::checkpointed` enforcement tests. |
| **PR 2: Batched Kernels (Paged GQA/QSA, Multi-Slot GDN/PLE, Parameterized `kernels/head`, In-Graph Table Patch)** | `src/kernels/attn/gqa_decode_paged.cu` (+ `gqa_prefill` `block_table` + `gqa_qsa.h` + `patch_block_tables`), `src/kernels/gdn/{conv1d,recurrent}.cu` (`*_batched` + `l2::*_cs`), `src/kernels/head/` (parameterized `B <= 32`, `softcap`, `logit_bias`, in-graph `penalties`, `bitmasks`, `logprobs`, `NaN`/empty-mask guard, `(slot_seed, slot_step)` RNG), `src/models/qwen4/kernels.{h,cu}`, `nn::Linear`/`nn::MoE` FP8 cutover `m >= 16`. Register all new L0 binaries in `scripts/racecheck.sh`. | ~1,150 | **`0` hot spills** (`sm_86`/`sm_89`/`sm_120`/`sm_120a`, **CUDA 12.8 & 13.4**); **`0` `racecheck` / `synccheck` / `memcheck` errors** (including `slot_id = -1` CTA-0 padding & `int64_t` >4 GiB stride test); bit-exact / FP64-oracle parity across `B ∈ {1,2,3,4,7,8,16,32}`, heterogeneous `seq_lens`, `bf16`/`fp8`/`seal4`/`seal2` + sparse QSA + mixed sampling/XGrammar. |
| **PR 3: Qwen4 Unified Paged Runtime + `LiveEngine` Batch Loop + OpenRouter Ops & Bench** | `src/models/qwen4/{internal.h,qwen4.cpp,forward.cpp,spec.cpp}` (unified paged KV for `B >= 1`, `GraphCache >= 64` w/ complete `BatchGraphKey`, `nn::Ctx::measure()` across `{1,2,4,8,16,32}`, fix `qwen4.cpp:1098` `wide_graphs_.clear()`, SealKV per-slot `kv_sink`/`kv_win` in branch ckpt, bulk `pack_pages`/`unpack_pages` bounce buffer), `src/engine/{batch_runner,live,scheduler,options}.{h,cpp}` (**delete `src/engine/session.{h,cpp}`**, `SchedulerStats::running` `bool -> int`), `src/serve/{http,chat,openai,anthropic,metrics}.{h,cpp}` (defer Anthropic SSE `message_start` to `on_prefill`, fix `input_tokens` billing + `cache_creation_input_tokens` + `cache_control` breakpoints, reject `best_of != 1`, `ThreadPool` `[32,256]`, `/ready` + `SIGTERM` drain, `/metrics`), `src/cli/{args,serve,bench,hud}.{h,cpp}`, `src/core/os/`. | ~1,150 | **`B = 1` zero-regression (`>= -0.5%`, `<= 2 MiB` VRAM at `--max-batch 1`, `decode_graph=ON spec_graph=ON`, `0` perf warns)**; eager vs graph bit-identity at `B = 1, 4, 8, 16`; `B = 1` vs `B = 4, 8` bit-exact greedy parity (`KL < 1e-4` at `B = 16, 32`); SealKV Radix fork parity at `L = 64, 200, 512, 1024`; **`B=1` spec crossing 16-tok page boundary + `B=1 → B=2 → B=1` `drafter_synced` guard test**; **streaming Anthropic `message_start` `input + cache_read + cache_creation == prompt_tokens` test**; **preemption resume billing/RNG/penalty/evicted-page invariance test**; **200-cycle multi-tenant isolation test (`KL == 0.0`)**; `FakeBatchedRuntime` + real `KvPool` `cpu-tsan` `5×` loop (16 clients, preemption, slow-SSE eviction, `SIGTERM` drain); **1,000-req soak (`profile_mem.py --max-vram-leak-mb 0 --max-swap-mb 0`)**; **PRO 6000 OpenRouter SLO gate:** `B = 16 >= 3.5×` agg `tok/s`, `< 30 ms` cached TTFT, `p99 ITL <= 2.5×` during 32K cold prefill, `nsys` `cudaGraphLaunch = 100%` & `cudaDeviceSynchronize = 0`. |
| **PR 4: Inkling-2-Mini Unified Paged Runtime** | `src/kernels/attn/decode_paged.cu` (paged full visits `k8v4`/`fp8`/`bf16`/`seal4` + `slot_id`-indexed sliding rings & 4 convs), `src/models/inkling2/{state,decode,inkling2}.{h,cpp}` implementing the exact same 6 `ModelRuntime` hooks. | ~650 | Inkling-2 `B = 1` zero-regression (`[-0.5%, +0%]`), `B = 4/8` batch invariance + 200-cycle multi-tenant isolation (`k8v4`, `fp8`, `seal4`), `0` spills (`sm_86`/`sm_89`/`sm_120`, CUDA 12.8 & 13.4), `0` racecheck/memcheck hazards. |

---

## 9. Hard Benchmark & Release Sign-Off Protocol

```bash
# 1. CPU Sanitizers (5x TSan stress loop)
cmake --workflow --preset cpu-asan
cmake --workflow --preset cpu-tsan
for i in 1 2 3 4 5; do
  TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" ./build/cpu-tsan/test_concurrency || exit 1
done

# 2. Static, Spill (CUDA 12.8 & 13.4), and GPU Sanitizer Gates
python3 scripts/perf_lint.py --strict
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/check_spills.py build/dev --strict-hot
bash scripts/racecheck.sh build/sm89
compute-sanitizer --tool memcheck --error-exitcode 1 ./build/sm89/test_model_batch_isolation

# 3. 1,000-Request Mixed-Concurrency + Cancel Soak & Tight-Resource Cap
python3 scripts/profile_mem.py --repeat 2 --forbid-nonzero --forbid-oom --forbid-orphans \
  --max-swap-mb 0 --max-vram-leak-mb 0 -- \
  ./build/sm89/seppia bench /path/to/MODEL --concurrency 16 --requests 1000 --cancel-rate 0.15 --mixed-prefill

# 4. OpenRouter Mixed-Load SLO & Concurrency Sweep (PRO 6000, 4090, 3090)
./build/sm120/seppia bench /path/to/Qwen4-35B-A3B-FP8 --quant kv=fp8,dense=fp8 \
  --concurrency 1,2,4,8,16,32 --mixed-prefill --tokens 256
```
