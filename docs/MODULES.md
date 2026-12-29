# Seppia · Module Map, File Names & Namespaces (Blueprint v4)

Seppia builds explicit `STATIC` targets for core, mem, cuda, weights, lora, nn, models, and most kernel libraries (with `seppia_library()` used only on flat non-model utility folders; `*_120a.cu` is filtered out of `seppia_kernels_moe` into a dedicated `CUDA_ARCHITECTURES 120a-real` / `CUDA_SEPARABLE_COMPILATION OFF` object library when CUDA Toolkit >= 12.8 and `sm_120a` is enabled; `SEPPIA_HAS_SM120A=1` is exported `PUBLIC` on `seppia_cuda` so both `seppia_cuda` and `seppia_kernels_moe` agree). Every `.h` file is 100% NVCC-free; `__device__`/PTX templates live strictly in `.cuh` (included only by `.cu`). Pure-host CUDA API wrappers compile as `.cpp` against `CUDA::cudart` (zero `nvcc` overhead). Calls go strictly downward — zero cycles.

---

## 1. Static-Library Dependency DAG

All CPU libraries link `seppia_core` (`perf.h` has zero `include/seppia/` deps; `convert.h`/`gguf.h` share header-only `weights::Storage`). `seppia_kernels_blas` (`CUDA::cublasLt`) is linked by `seppia_lora`, `seppia_nn`, and transitively by `seppia_models_common` / `seppia_model_inkling2` / `seppia_model_qwen4` (never by `attn`, `dense`, `moe`, `gdn`, `control`, or `head`). All `*_cuda` and `seppia_kernels_*` targets link `seppia_cuda`.

```text
seppia (single CLI binary: src/cli)
  ├── seppia_serve (src/serve + generated web_ui.h)         [CUDA-free]
  │     ├── seppia_engine_cpu (src/engine: fake, loop, kv_pool, kv_state, memory_map, options, schedule, scheduler, sources) [CUDA-free]
  │     │     ├── seppia_mem_plan (src/mem: plan, solver)   [CUDA-free]
  │     │     │     └── seppia_mem_core (src/mem: admission, capacity, profile) [CUDA-free]
  │     │     ├── seppia_tier_cpu (src/tier: disk, slab)    [CUDA-free]
  │     │     ├── seppia_models_registry                    [CUDA-free: registry.cpp — acyclic registry above family CPU targets]
  │     │     │     ├── seppia_model_inkling2_cpu           [CUDA-free: names, probe, prompt, load_plan]
  │     │     │     │     ├── seppia_models_common_cpu      [CUDA-free: expert_tier_plan, footprint, logprob_math, reclaim, spill/{cpu,avx2,avx512}]
  │     │     │     │     ├── seppia_spec_cpu               [CUDA-free: dflash2/config, gate, policy, suffix, suffix_hybrid, window]
  │     │     │     │     └── seppia_lora_cpu (src/lora: keys, stack, stack_parse) [CUDA-free]
  │     │     │     ├── seppia_model_qwen35_cpu             [CUDA-free: probe, prompt]
  │     │     │     ├── seppia_model_qwen4_cpu              [CUDA-free: ple, probe, prompt]
  │     │     │     ├── seppia_model_deepseek_cpu           [CUDA-free: engram, names, probe, prompt]
  │     │     │     ├── seppia_model_nemochonk_cpu          [CUDA-free: names, probe, prompt]
  │     │     │     └── seppia_model_muse_glimmer_cpu       [CUDA-free: names, probe, prompt, vision_layout]
  │     │     ├── seppia_models_common_cpu                  [CUDA-free: model-agnostic common runtime]
  │     │     ├── seppia_nn_dispatch (src/nn/dispatch.cpp)  [CUDA-free: single-router constexpr dispatch]
  │     │     └── seppia_weights_io (src/weights)           [CUDA-free: io/{gguf,safetensors,checkpoint,pack_v3}, policy, exl3, nvfp4_reorder, qcache, host_table, repack_{moe,mxfp4}, edit]
  │     ├── seppia_text (src/text)                          [CUDA-free]
  │     └── seppia_vision_cpu (src/vision: decode, resize)  [CUDA-free]
  ├── seppia_text
  ├── seppia_vision_cpu
  ├── seppia_cli_cpu (src/cli: args, banner, bench_suite, doctor, history, hud, plan_format, plan_run, ppl_eval, ...) [CUDA-free]
  └── seppia_engine_cuda (src/engine: live, validate)       [CUDA .cpp]
        ├── seppia_engine_cpu
        ├── seppia_weights_gpu (src/weights: exl3_upload, host_table_uva, edit_upload) [CUDA .cpp]
        ├── seppia_tier_cuda (src/tier: host_ram, make)     [CUDA .cpp: hugepage DMA + event fence]
        ├── seppia_spec_gpu (src/spec: dflash2, mtp, pending_commits, suffix_drafter, verify, make) [CUDA]
        ├── seppia_vision (src/vision: vit_merger + kernels) [CUDA]
        ├── seppia_models_common (src/models/common)        [explicit target: elastic, reclaim, kv_mirror, kv_resident, hybrid, logprob_capture, spill, step_graph]
        ├── seppia_model_inkling2 (src/models/inkling2)     [explicit target: Inkling-2-Mini + vision/draft kernels]
        ├── seppia_model_qwen35 (src/models/qwen35)         [explicit target: Qwen3.5 + MTP]
        ├── seppia_model_qwen4 (src/models/qwen4)           [explicit target: Qwen4-35B-A3B + MTP + PLE]
        ├── seppia_model_deepseek (src/models/deepseek)     [explicit target: DeepSeek + DSpark + Engram + vision kernels]
        ├── seppia_model_nemochonk (src/models/nemochonk)   [explicit target: Nemochonk + MTP + GDP + vision kernels]
        └── seppia_model_muse_glimmer (src/models/muse_glimmer) [explicit target: Muse-Glimmer + SWA + vision]
              ├── seppia_model_{inkling2,qwen35,qwen4,deepseek,nemochonk,muse_glimmer}_cpu
              ├── seppia_models_registry
              ├── seppia_models_common
              ├── seppia_spec_gpu
              ├── seppia_vision
              ├── seppia_lora (src/lora/fold.cu)            [explicit target: GPU LoRA/DoRA/Kron/LoHa fold]
              ├── seppia_nn (src/nn)                        [explicit target: ctx, tensor, norm, linear, mlp, embedding, attn, moe, head]
              └── seppia_kernels_{attn,blas,control,dense,gdn,head,moe,norm,rope}
                    ├── seppia_kernels_common               [.cuh headers + optional sm_120a nvfp4_quant_120a.cu]
                    └── seppia_cuda                         [CUDA: arena, buffer, check, device, device_probe, dma, doorbell, error, graph, heap, l2_window, pinned_ring, probe, stream, uploader, vmm]
                          ├── seppia_mem_core               [CUDA-free: admission, capacity, profile]
                          ├── seppia_nvml                   [CUDA-free: cuda::nvml dynamic loader & telemetry]
                          └── seppia_core                   [CUDA-free leaf: dma_wave, perf, os, log, url, zero include/seppia/ deps]
```

**CPU-only build (`SEPPIA_ENABLE_CUDA=OFF`, preset `cpu-tests`):** builds every CUDA-free library (`seppia_core`, `seppia_nvml`, `seppia_mem_core`, `seppia_mem_plan`, `seppia_weights_io`, `seppia_nn_dispatch`, `seppia_tier_cpu`, `seppia_lora_cpu`, `seppia_spec_cpu`, `seppia_vision_cpu`, `seppia_models_common_cpu`, `seppia_model_{inkling2,qwen35,qwen4,deepseek,nemochonk,muse_glimmer}_cpu`, `seppia_models_registry`, `seppia_text`, `seppia_engine_cpu`, `seppia_serve`, `seppia_cli_cpu`) and all pure-CPU `tests/cpu/<domain>/*.cpp` + `tests/fuzz/fuzz_corpus_replay.cpp` targets with zero CUDA headers. Each test links ONLY the library it tests.

---

## 2. Public Headers (`include/seppia/`, 100% NVCC-Free, 1:1 Namespace Bijection)

### Kernel-Safe POD Headers (Zero `<filesystem>`, `<string>`, `<vector>`, `<memory>`)
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/seppia/types.h` | `seppia` | `Stream`, `Event`, `Bf16`, `F16`, `Float2`, `Activation` (`k_activation_count`), `BasicDeviceSpan<Ptr>`, `DeviceSpan`, `ConstDeviceSpan`, `lookup_name()`, `lookup_value()` |
| `include/seppia/model_config.h` | `seppia` | `RopeKind`, trivially copyable `ModelConfig` (runtime geometry + `inkling2_mini()` preset) |
| `include/seppia/kv.h` | `seppia::kv` | `Format`, `Spec`, `CacheView` (plain C arrays, 16B-aligned base pointers), `spec()`, `is_low_bit()`, `blocks()`, `k_bytes()`, `v_bytes()`, `aux_bytes()`, `visit_bytes()`, `total_bytes()`, `name_of()`, `parse()` |
| `include/seppia/weights.h` | `seppia::weights` | `Container`, `Storage`, unified 40-format `QuantFormat` (`fp8 = fp8_e4m3`), `Role`, `QuantCap`, `FormatSpec`, `format_spec()`, `ActMode`, `ActConfig`, `GateUpLayout`, `Dense` (`act`, `group_elems = 0`), `Expert` (`act`), `storage_bytes(type, row_elems, rows)`, `name_of()`, `parse_quant_format()`, `parse_dense()`, `parse_expert()` |
| `include/seppia/gpu_facts.h` | `seppia::gpu` | `Facts` (`std::array<char, 128> name`, exact `cc == 120` `has_block_scaled_mma`, multi-CTA `has_clusters`, CUDA 12.8 `has_graph_conditionals`), `AttnPath`, `DenseM1Path`, `MoeDownPath`, `MoeMmaPath`, `PrefillGemmPath`, `SlidingPrefillPath`, `GatesRouterPath` (default `non_coop`), `Paths` (plain `bool l2_evict_first`, `bool l2_persist_state`, `bool pdl`, single `MoeDownPath moe_down`) |
| `include/seppia/edit_visit.h` | `seppia::weights::edit` | `AblationKind`, `Visit` (`<= 40 B`, `ablation_params` `[weight, offset, floor, detector_threshold]`) |

### Host-Only Seam Headers
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/seppia/weights_policy.h` | `seppia::weights` | `LayerOverrides` (`dense`, `wproj`, `wo`), `Policy` (`wproj[24]`, `wo[24]`, `w13_expert[24]`, `w2_expert[24]`), `parse_overrides()`, `resolve()`, `summarize()`, `hash()` |
| `include/seppia/gpu.h` | `seppia::gpu` | `Support`, `Preset`, `CtxMode`, `CtxLimit`, `PathOverrides`, `Precision`, `Overrides`, `Profile`, `read()`, `is_supported()`, `pick()`, `describe()`, `fit_ctx()`, `name_of()`, `parse()` |
| `include/seppia/edit.h` | `seppia::weights::edit` | `Kind`, `name_of()`, `Settings`, move-clearing `Plan` (`hash`, `attn[48]`, `mlp[48]`), `load()` |
| `include/seppia/draft.h` | `seppia::draft` | `Kind`, `Mode`, `Settings`, `Proposal` (`max_tokens`, `host_count`, `logits_stride_elems` % 4 == 0, fixed-address lifetime), `SharedWeights`, `Drafter` (`proposal_buffers()`, `fingerprint_hash()`, `advance()`, `finish_round()`), `name_of()`, `parse()`, `make()` |
| `include/seppia/tier.h` | `seppia::tier` | `Kind`, `Location`, `HostMode`, `Fingerprint` (serialized field-by-field), `Entry`, `Meta`, `PrefixMatch`, `Usage`, `Stats`, `Settings`, `Store` (D2H/H2D `cuda::Event` + `cudaStreamWaitEvent` + `restore_bytes` sync + full-entry strict-prefix), `make()` |
| `include/seppia/mem.h`, `admission.h`, `memory_plan.h` | `seppia::mem` | Single `seppia::mem` accounting & simulation API: `plan_headroom()`, `plan_pin_budget()`, `kv_extent()`, `reconcile_pages()`, `observe_device_capacity()`, `Resource`, `Account`, `Limit`, `Snapshot`, `PhaseCost`, `Fit`, `simulate()` |
| `include/seppia/vision.h` | `seppia::vision` | `ResizePolicy`, `GridSpec`, `PromptImage`, vision dimensions & resize helpers |
| `include/seppia/engine.h` | `seppia` | `CancelToken`, `TokenConstraint`, `Sampling`, `Prompt`, `ReuseMode`, `FinishReason`, `TokenLogprob`, `WarmStats`, `GenerateStats`, `LiveStats`, `MemoryMap`, `PleIoPreference`, `Options`, `Engine`, `open_engine()` |

---

## 3. Source Tree (`src/`, Explicit Targets, Zero Stutter)

### `src/core/` (host targets) — `seppia_core` (100% CUDA-free leaf, zero `include/seppia/` deps in `perf.h`)
| File | Namespace | One-Line Job |
|---|---|---|
| `check.h` | `seppia` | `SEPPIA_UNREACHABLE()`, `SEPPIA_CHECK()` host boundary invariant macros |
| `convert.h` | `seppia` | Exact `bf16_to_f32`, `f32_to_bf16`, `f16_to_f32`, `f32_to_f16` (uses unified `weights::Storage` — no duplicate `DType`) |
| `math.h` | `seppia::math` | `align_up()`, `ceil_div()`, `splitmix64()` |
| `parse.h`, `parse.cpp` | `seppia::parse` | `fail()`, `ascii_lower()`, `named()`, `name_of()`, `bytes()`, `check_json_depth()` (100% `<nlohmann/json.hpp>`-free) |
| `json.h` | `seppia::parse` | Dedicated JSON leaf (`json_checked()`, `try_json_checked()`, sole allowed `nlohmann::json::parse` site enforced by `unchecked-json-parse`) |
| `string_map.h` | `seppia` | Transparent heterogeneous `StringHash` and `StringMap<V>` for zero-alloc `string_view` lookups |
| `bump.h` | `seppia` | Dual-pass `Bump::measure()` / `over()` / `fork()` / `take_max()` |
| `layout.h`, `layout.cpp` | `seppia::layout` | `Slot`, `Placement`, `pack_slots()` greedy largest-first lifetime interval packer |
| `log.h`, `log.cpp` | `seppia::log` | Atomic single-`fwrite` structured `<word> key=value` stderr logger + `spdlog` init |
| `perf.h`, `perf.cpp` | `seppia::perf` | Zero-seam `[seppia:perf]` telemetry enum-indexed `Metrics` (`GraphKind`/`GateKind`, `RequestScope`, `Summary`) + header-only NVTX3 `Range` |
| `os.h`, `os/direct_io_internal.h`, `os/{direct_io,fs,mapped,mem,proc,term}.cpp` | `seppia::os`, `seppia::env` | `MappedFile` (RAII `mmap` + direct/cached I/O), `DirectWriter` (`io_uring`/Win32 Overlapped), `AsyncPrefaulter`, `open_file_write`/`sync_file`/`atomic_replace`, CSPRNG `os::random_bytes()`/`try_random_bytes()`, `os::SignalWaiter`, cgroup v1/v2 `HostMemInfo`, `env::{str,integer,integer_or,floating,floating_or,flag}` |

### `src/cuda/` — `seppia_cuda` & `seppia_nvml` (single `seppia::cuda` namespace; 100% `.cpp` except `device_probe.cu`)
| File | Namespace | One-Line Job |
|---|---|---|
| `check.h`, `error.h` | `seppia::cuda` | `CUDA_CHECK()`, `check()`, CUDA error classifiers, semantic cold-path `Stream` drains `sync_download()`, `sync_setup()`, `drain_teardown()` |
| `stream.h`, `doorbell.h`, `pinned_ring.h` | `seppia::cuda` | RAII `OwnedStream`, `Event` (`cudaEventDisableTiming`) drains, mapped-host `Doorbell`, and `PinnedRing` |
| `device.cpp`, `device_probe.cu`, `l2_window.h` | `seppia::gpu`, `seppia::cuda` | `gpu::read()` querying all `Facts` once at startup (exact `cc == 120` `SEPPIA_HAS_SM120A`, cluster size `>= 2`, CUDA 12.8 `SWITCH`), SSOT `SEPPIA_L2_HINTS`, `cuda_toolkit_version()`, `l2_hints_enabled()`, and L2 persistence window RAII |
| `probe.{h,cpp}`, `nvml.{h,cpp}` | `seppia::cuda`, `seppia::cuda::nvml` | Sole `cudaMemGetInfo` / `observe_memory` owner, Ledger `pin` budget from `mem::plan_pin_budget()`, and dynamic `cuda::nvml::Api` telemetry loader |
| `heap.{h,cpp}`, `vmm.{h,cpp}` | `seppia::cuda` | CUDA VMM `Heap` querying `cuMemGetAllocationGranularity(MINIMUM)` + VA pre-reservation, `VmmReservoir`, and atomic `transfer_vmm()` |
| `arena.h`, `buffer.{h,cpp}` | `seppia::cuda` | Single-allocation `Arena` consuming `layout::pack_slots()`, RAII `DeviceBuffer`, `PinnedHost`, `MappedHost`, budget-checked `try_pin()` / `try_map()` |
| `dma.{h,cpp}`, `uploader.{h,cpp}` | `seppia::cuda` | `DmaBatch` (consuming pure-CPU `src/core/dma_wave.{h,cpp}`) and batched `Uploader` (2×64 MiB pinned bounce buffers + 4-thread `pread` pool) |
| `graph.{h,cpp}` | `seppia::cuda` | RAII `Graph` + CUDA 12.8 conditional `SWITCH` node handles (`capture()`, `launch(stream)`, move-only) |

### Seam & Adaptation Modules (`mem/`, `weights/`, `tier/`, `lora/`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/mem/{admission,capacity,profile}.{h,cpp}` | `seppia_mem_core` [CPU] | `seppia::mem`, `seppia::gpu` | Pure-CPU `mem::Ledger` + `mem::Reservation` + `mem::ScopeLock`, `mem::observe_device_reading()`, and `gpu::{is_supported,pick,describe,has_sm120a_image}()` |
| `src/mem/{layout.h,pool.h,plan.{h,cpp},solver.{h,cpp}}` | `seppia_mem_plan` [CPU] | `seppia::mem` | Pure-CPU `mem::plan()`, `mem::simulate()`, `mem::reconcile_pages()`, `mem::pick_pool()`, `mem::pick_verify_bucket_rows()`, `mem::format_layout()`, and VMM solver (zero `nlohmann_json`) |
| `src/weights/{io/{gguf,safetensors,checkpoint,pack_v3}.{h,cpp},policy.cpp,probe_hf_prefix.{h,cpp},weight_layout.h,tile_layout.h,exl3.{h,cpp},nvfp4_reorder.{h,cpp},qcache.{h,cpp},host_table.{h,cpp},repack_moe.{h,cpp},repack_mxfp4.{h,cpp},edit.{h,cpp}}` | `seppia_weights_io` [CPU] | `seppia::weights` | Pure-CPU checkpoint I/O (Safetensors/GGUF/pack_v3), `weights::Policy`, pure-CPU tile layouts (`tile_layout.h`), EXL3/NVFP4/MXFP4/s8tc repacking, `qcache` (v3), host tables, and activation edit parsing (exported in `seppia_sdk`) |
| `src/weights/{exl3_upload.{h,cpp},host_table_uva.{h,cpp},edit_upload.{h,cpp}}` | `seppia_weights_gpu` [CUDA `.cpp`] | `seppia::weights` | GPU uploaders for EXL3 slabs, UVA-mapped host tables, and activation edit vectors |
| `src/tier/{budget.h,prefix.h,slab.{h,cpp},disk.{h,cpp}}` | `seppia_tier_host` [CPU] | `seppia::tier` | Auto host-RAM budget calculator (`budget.h`), `Slab` first-fit gap allocator, LRU eviction, prefix matching, and NVMe disk KV parking tier |
| `src/tier/{host_ram.cpp,make.cpp}` | `seppia_tier_cuda` [CUDA `.cpp`] | `seppia::tier` | `HostRam` (2 MiB hugepage pinned slab + per-entry `cuda::Event` fence + optional `spill_tier`) & `tier::make()` |
| `src/lora/{lora.h,stack_types.h,keys.cpp,stack.cpp,stack_parse.cpp}` | `seppia_lora_host` [CPU] | `seppia::lora` | Model-agnostic LoRA/DoRA/Kronecker/LoHa adapter key parsing & multi-adapter stacking (`AliasTable` + `std::variant<DenseAdapter, MoeAdapter>`) |
| `src/lora/{fold.cu,lora_internal.cuh}` | `seppia_lora` [CUDA] | `seppia::lora` | GPU weight folding for dense and MoE LoRA adapters |

### `src/kernels/` — Pure Compute Primitives (Zero Alloc, Zero Sync, Zero Mutable `__device__` Mailboxes)
Every kernel header exposes a `Workspace` struct + CPU-callable `WorkspaceBytes { scratch_bytes, counter_bytes } workspace_bytes(const gpu::Facts&, const gpu::Paths&, ...)` so transient scratch packs with phase lifetimes while persistent zero-initialized atomic CTA counters get non-aliasing `[0, inf)` lifetime in `layout::pack_slots()`.
| Subfolder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `common/{arch.cuh,attr_cache.h,convert.cuh,dispatch.cuh,exl3_device.cuh,fp8x.cuh,l2.cuh,mma.cuh,pdl.cuh,quant_blocks.cuh,s8tc_moe_layout.h,topk.cuh,tree_spec.h}` | `seppia_kernels_common` | `seppia::kernels` | L2 cache helpers (`l2.cuh`), unified PDL (`pdl_wait_fenced`), MMA (`m16n8k16`/`ldmatrix`/`movmatrix`), BF16/INT8 converts, per-arch FP8, `16x256` `s8tc` MoE super-tile layout (`s8tc_moe_layout.h`), EXL3 & GGUF K-quant block decoders |
| `blas/{blas.h,blas.cpp}` | `seppia_kernels_blas` [CUDA `.cpp`] | `seppia::kernels::blas` | ONE cached cuBLASLt `Plan` cache + `gemm()` + `check()` (`CUDA::cublasLt` linked here only) |
| `attn/{attn.h,gqa_qsa.h,common.cuh,kv_codec.cuh,seal_codec.cuh,gqa_common.cuh,decode_*.cu,prefill*.cu,gqa_*.cu,qsa_indexer.cu,seal_pack.cu,dispatch.cpp}` | `seppia_kernels_attn` | `seppia::kernels::attn` | Seam 2: BF16/FP8, low-bit (`int8`/`k8v4`/`int4`/`fp4`/`tq4`/`tq3`), SealKV (`seal4`/`seal42`/`seal3`/`seal2`), and Qwen4 GQA + QSA sparse attention |
| `dense/{dense.h,small_gemm.h,weight_tile.cuh,gate_common.cuh,reduce.cuh,gemv.cu,dequant.cu,exl3_dense.cu,mix.cu,gates.cu,router.cu,rows.cu,s8tc.cu,s8tc_tiles.cuh,small_gemm.cu}` | `seppia_kernels_dense` | `seppia::kernels::dense` | Seam 5: `WeightTile<Fmt>` decode GEMV/proj/head, EXL3 dense, `s8tc` INT8 TC GEMM, `dequant_rows()`, `mix` (fused ablation+steer), `gates`, `router`, `embed`, prefill row ops |
| `moe/{moe.h,cache.h,moe_device.cuh,up.cu,down.cu,exl3_moe.cu,lora.cu,repack.cu,route.cu,s8tc.cu,wgemm.cu,cache.cu}` (+ optional `{up,down}_120a.cu`) | `seppia_kernels_moe` | `seppia::kernels::moe` | Seam 5: decode `up`/`down` (`fp8_block` native HF block-128 FP8, NVFP4, MXFP8, K-quants, IQ4_XS), zero-VRAM `16x256` coalesced `s8tc` super-tiles (`repack.cu`, `s8tc.cu`), EXL3 MoE, fused MoE LoRA, prefill `route`, grouped `wgemm`, and on-device GPU per-expert LRU slot cache (`cache.cu`) |
| `gdn/{gdn.h,gdn_device.cuh,conv1d.cu,norm_gated.cu,prefill.cu,recurrent.cu}` | `seppia_kernels_gdn` | `seppia::kernels::gdn` | Gated DeltaNet recurrent/prefill, causal conv1d, and sigmoid-gated RMSNorm for Qwen4 |
| `control/{control.h,ops.cu}` | `seppia_kernels_control` | `seppia::kernels::control` | Pipelined width-1 chain advance/undo, verify rollback, CUDA conditional switch ops |
| `head/{head.h,head_device.cuh,pruned_unembed.h,topk_lm_head.h,select.cu,radix.cu,bitmask.cu,penalties.cu,pruned_unembed.cu,topk_lm_head.cu}` | `seppia_kernels_head` | `seppia::kernels::head` | Vectorized `argmax`, exact Tensor Core pruned unembed across all 21 `(QuantFormat, DenseLayout)` pairs (`13` `row_major` + `8` `s8tc_16x32`), fused Q6_K/dense top-k LM head (`q6k_lm_head_topk`, `topk_candidates`, `topk_merge`), GPU grammar bitmask, penalties, top-k/top-p radix sampling, Gumbel-max |
| `norm/{norm.h,norm.cu}` | `seppia_kernels_norm` | `seppia::kernels::norm` | RMSNorm, LayerNorm, GELU, SiLU, SwiGLU, residual/bias ops |
| `rope/{rope.h,rope.cu}` | `seppia_kernels_rope` | `seppia::kernels::rope` | Zero-spill NeoX + YaRN rotary embeddings with Cody-Waite `2*pi` reduction |

### `src/nn/` & `src/models/` — Reusable Primitives & Multi-Model Runtimes (Explicit Targets, Zero `GLOB`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/nn/{dispatch.{h,cpp},ctx.h,tensor.h,nn_internal.h}`, `{norm,linear,mlp,embedding,attn,moe,head}.{h,cpp}` | `seppia_nn_dispatch` [CPU], `seppia_nn` | `seppia::nn` | CUDA-free single-router dispatch (`pick_{linear,moe,head,mlp}_path`, `StepPhase`), trivially copyable NVCC-free primitives (`RmsNormRef`), and `nn::Ctx::measure()` / `over()` / RAII `c.scope()` scratch bump allocator |
| `src/spec/{draft_io.h,gate.{h,cpp},make.cpp,mtp.{h,cpp},mtp_pool.{h,cpp},pending_commits.{h,cpp},policy.{h,cpp},round.h,suffix.{h,cpp},suffix_drafter.{h,cpp},suffix_hybrid.{h,cpp},verify.{h,cpp},window.h}`, `dflash2/{config,forward,graph,load,slots}.{h,cpp}`, `dflash2/kernels/*.{cuh,cu}` | `seppia_spec_cpu` [CPU], `seppia_spec_gpu` | `seppia::spec`, `seppia::spec::dflash2`, `seppia::draft` | Unified speculative decoding (`spec::VerifyModel`, `spec::run_verify`, `spec::PendingCommits`, `spec::MtpDrafter`, `spec::SuffixHybridDrafter`, `spec::dflash2` block-diffusion drafter) |
| `src/vision/{decode,resize,stb_image_impl,vit_merger}.{h,cpp}`, `kernels/{device.cuh,vit_merger.cu}` | `seppia_vision_cpu` [CPU], `seppia_vision` | `seppia::vision` | Native PNG/JPEG/GIF/BMP/WebP decode (`vision::DecodeScope`), fast RGB resize, content-hash token IDs, and shared ViT-merger vision encoder & CUDA kernels |
| `src/models/common/{registry,elastic_plan,elastic,reclaim,kv_mirror,kv_resident,expert_tier,expert_tier_plan,footprint,kv_lifecycle,loader,logprob_capture,logprob_math,sampler,step_graph}.{h,cpp}`, `{adapter_stage,batch,graph,head_policy,hybrid,model,probe,pruned_head,spill_moe}.h`, `hybrid/kernels/{device.cuh,ops.cu}`, `spill/{cpu.{h,cpp},avx2.cpp,avx512.cpp,forward.cpp}` | `seppia_models_common_cpu`, `seppia_models_registry`, `seppia_models_common` | `seppia::models` | Model-agnostic `models::Model` interface, acyclic `config.json` + GGUF auto-detection registry (`seppia_models_registry`), RAII `models::Loader`, `finalize_family_footprint`, `models::StepKey` + `StepGraphCache::seal()` + `spill::Window` + `warm_runtime_graphs`, `models::PagedKv` + `KvSlots` elastic KV & slot lifecycle, `PrunedHead::try_init`, hybrid GDN/QSA ops (`hybrid/`), and CPU/GPU MoE expert spill runtime (`spill/`) |
| `src/models/inkling2/{arch.h,internal.h,dspark.h}`, `{names,probe,prompt,load,state,vision,inkling2}.{h,cpp}`, `{batch,forward,spec}.cpp`, `dspark/{load,forward}.cpp` + `kernels/{vision,draft}/` | `seppia_model_inkling2_cpu`, `seppia_model_inkling2` | `seppia::models::inkling2` | Self-contained Inkling-2-Mini `inkling2::Model` (`nn::Ctx` prefill/decode/vision scratch, SealKV, CUDA 12.8 conditional switch graphs, DSpark + hybrid drafter) |
| `src/models/qwen35/{arch.h,internal.h,mtp.h}`, `{adapters,probe,prompt,qwen35}.{h,cpp}`, `{batch,forward,load,state}.cpp`, `mtp/{load,forward}.cpp` | `seppia_model_qwen35_cpu`, `seppia_model_qwen35` | `seppia::models::qwen35` | Self-contained Qwen3.5 `qwen35::Model` (GDN + GQA hybrid layers, shared ViT-merger vision, `spec::MtpDrafter` + DFlash2 drafters) |
| `src/models/qwen4/{arch.h,internal.h,mtp.h,kernels.h}`, `{adapters,ple,probe,prompt,qwen4}.{h,cpp}`, `{batch,forward,load,spec,state}.cpp`, `mtp/{load,forward}.cpp`, `kernels/{hc_cluster,ops,slots}.cu` | `seppia_model_qwen4_cpu`, `seppia_model_qwen4` | `seppia::models::qwen4` | Self-contained Qwen4-35B-A3B `qwen4::Model` (GDN + GQA/QSA hybrid layers, 0-GiB host-RAM PLE n-gram table, per-expert GPU LRU cache, `spec::MtpDrafter` + DFlash2 drafters, shared ViT-merger vision) |
| `src/models/deepseek/{arch.h,state.h,dspark.h}`, `{deepseek,engram,forward,load,names,probe,prompt,vision}.{h,cpp}`, `state.cpp`, `dspark/{load,forward}.cpp` + `kernels/{dspark,engram,vision}.cu` | `seppia_model_deepseek_cpu`, `seppia_model_deepseek` | `seppia::models::deepseek` | Self-contained DeepSeek `deepseek::Model` (MLA + MoE + Engram + DSpark speculative drafter + vision) |
| `src/models/nemochonk/{arch.h,internal.h,mtp.h,kernels.h}`, `{load,names,nemochonk,probe,prompt,state,vision}.{h,cpp}`, `{batch,decode,prefill,spec}.cpp`, `mtp/{load,forward}.cpp`, `kernels/{gdp,gdp_wy,vision,wide_residual}.cu` | `seppia_model_nemochonk_cpu`, `seppia_model_nemochonk` | `seppia::models::nemochonk` | Self-contained Nemochonk `nemochonk::Model` (GDP + GQA hybrid layers, MoE spill, `spec::MtpDrafter` drafter, vision encoder) |
| `src/models/muse_glimmer/{arch.h,internal.h,names.h,vision_layout.h}`, `{adapters,muse_glimmer,names,probe,prompt,vision_layout}.{h,cpp}`, `{batch,forward,load,state,vision}.cpp`, `kernels/` | `seppia_model_muse_glimmer_cpu`, `seppia_model_muse_glimmer` | `seppia::models::muse_glimmer` | Self-contained Muse-Glimmer `muse_glimmer::Model` (SWA + full GQA hybrid layers, DFlash2 drafter, vision encoder) |

### `src/text/`, `src/engine/`, `src/serve/`, `src/cli/`, `web/`
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/text/{unicode,pyjson,jinja,tokenizer,chat,channels,tool_args,grammar}.{h,cpp}`, `limits.h`, `chat_internal.h`, `chat_stream.cpp`, `chat_tool.{h,cpp}` | `seppia_text` [CPU] | `seppia::text` | Transparent `string_view` BPE tokenizer (+ GGUF embedded loader), Jinja templates, `limits.h` parser/stream bounds, unified `text::Channels` & reversible `text::ThinkState`, `text::coerce_tool_args`, O(1) incremental `StreamParser`, `pyjson`, XGrammar integration |
| `src/engine/{fake,kv_hash,kv_pool,kv_state,loop,memory_map,options,schedule,scheduler,sources}.{h,cpp}` | `seppia_engine_cpu` [CPU] | `seppia::engine` | Single `Options` parser & validator (only non-CLI `getenv` site), `Loop` + virtual `LoopDevice` / `TokenStream` (zero callback bags), `KvPool` / `KvState` (async background checkpoint park), FIFO `Scheduler`, `make_memory_map()`, `FakeEngine` |
| `src/engine/{live.cpp,validate.{h,cpp}}` | `seppia_engine_cuda` [CUDA `.cpp`] | `seppia::engine` | Live GPU engine (`open_engine()`), `[seppia:perf]` emit, and `validate` logits driver |
| `src/serve/{admin,chat,history,http,i18n,media,metrics,openai,openapi,pipeline,protocol,reactor,router,telemetry,trace}.{h,cpp}`, `{anthropic,completions,responses}.cpp`, `{auth,routes}.h`, `web/index.html` -> `${CMAKE_BINARY_DIR}/generated/serve/web_ui.h` | `seppia_serve` [CPU] | `seppia::serve` | Unified HTTP/SSE pipeline (`pipeline.{h,cpp}`: `PumpStatus`, sliding `WriteBuf`, exception-safe `TaskPool`/`ParsePool`/`MediaFetchPool`/`SwapPool`, `serve::Zdr` + CSPRNG salt, `serve::Caches`), `ModelRouter` (`serve::SlotPin` + destroy-before-publish swap), 7-step SIGTERM/`Server::stop()` unwind, OpenAI/Anthropic/Responses/Admin APIs, OpenAPI 3.1.0, constant-time API key auth (`auth.h`), telemetry & chat UI |
| `src/cli/{args,banner,bench_suite,doctor,history,hud,models_preset,opencode,plan_format,plan_run,ppl_eval,sampling_defaults,sfumato_ui,warm}.{h,cpp}`, `commands.h`, `{main,serve,bench,ppl,validate,warmup,suffix_build,plan}.cpp` | `seppia_cli_cpu` [CPU], `seppia` [CLI bin] | `seppia::cli`, `seppia::cli::bench`, `seppia::cli::doctor` | Unified `seppia` binary (`serve \| warmup \| suffix-build \| bench \| ppl \| validate \| doctor \| plan`), `llm-serving-bench v3.3` runner, teacher-forced perplexity (`ppl`), HUD, `ArgParser` |

---

## 4. Test Layout (`tests/common/`, `tests/cpu/<domain>/<name>.cpp`, `tests/l0/`, `tests/l1/`, `tests/fuzz/`, Target-Scoped Linking)

Tiny helper-only library `seppia_test_support` (assertion macros + timing + shared fixtures in `tests/common/`, no `main()` — every test TU defines `int main()`) links per test. All GPU tests (`l0` & `l1`) set `RESOURCE_LOCK gpu` and `SKIP_RETURN_CODE 77` (skip cleanly on GPU-less hosts or when `SEPPIA_MODEL_PATH` is unset); `-fno-fast-math -ffp-contract=off` is scoped strictly to L0 oracle TUs; `scripts/check_cuda_sanitizers.py` auto-discovers all `-L l0` tests via CTest for `memcheck`/`synccheck`/`racecheck`/`initcheck`.

- **`tests/common/`**: shared test fixtures and harnesses (`test_support.h`, `gpu_support.h`, `l0_harness.h`, `gpu_profiles.h`, `matrix_ledger.h`, `contract_runtime.{h,cpp}`, `family_laws.{h,cpp}`, `family_laws_cpu.{h,cpp}`, `synthetic/*`, `plan_fixtures.h`, `gguf_writer.h`, `pack_v3_writer.h`, `tq_tables.h`, `test_chat_format.h`, `serve_fixture.h`, `{inkling2,nemochonk,qwen4}_chat_fixture.h`).
- **`tests/cpu/<domain>/` & `tests/fuzz/`** (`ctest -L cpu`, 0-skip + `-L mt` true multi-threaded suites): mirrors `src/` 1:1 (`cli/`, `core/`, `cuda/`, `engine/`, `lora/`, `mem/`, `models/`, `nn/`, `serve/`, `spec/`, `text/`, `tier/`, `vision/`, `weights/`, plus `tests/fuzz/fuzz_corpus_replay.cpp`), anchored by universal contract pillars (`family_cpu_contract`, `quant_contract`, `serve_route_contract`, `cli_flag_contract`, `seppia_vopr`, `seppia_vopr_mt`, `soak_7day_virtual_clock`, `fuzz_corpus_replay`).
- **`tests/l0/`** (`ctest -L l0`, GPU synthetic + FP64 oracles + 2-run bit-identity in `quant_kernel_contract` + 6-family **U1–U9** `family_contract` + `dma_stream_hazard_contract` + `check_cuda_sanitizers.py`).
- **`tests/l1/`** (`ctest -L l1`, GPU + real model weights):
  `real_weight_contract` (auto-discovered U1–U9 real-checkpoint parity, graph, reuse, drafter, vision, and cancellation laws).

---

## 5. CLI Serving Reference (`seppia serve` / `bench` / `ppl` / `validate`)

> For the complete flag, alias, profile, warmup preset, and `SEPPIA_*` environment variable reference across all 7 subcommands (`serve`, `warmup`, `suffix-build`, `bench`, `ppl`, `validate`, `doctor`), see [CLI.md](CLI.md).

```bash
# 512K context + vision tower + DSpark drafter + pinned-RAM/NVMe KV parking on 24 GB GPUs
seppia serve /path/to/Inkling-2-Mini \
  --quant dense=int8,kv=k8v4,vision=int8 \
  --ctx auto --vision --spec \
  --kv-host-budget auto --kv-disk /mnt/stash4t/seppia-kv --kv-disk-budget 64G
```

| Flag | Scope | Behavior |
|---|---|---|
| `--quant COMP=FMT[,...]` | All commands | Unified repeatable quantization spec (`dense={bf16,fp8,int8,int4}`, `exl3_dense={native,q8_0}`, `draft={int4,int8,bf16}`, `kv=<fmt>`, `vision={auto,bf16,fp8,int8,int4,w4a8}`). Legacy `--dense` and `--kv` flags are rejected. |
| `--ctx N\|auto` | All commands | Fixed context size or `auto` (`auto` fits up to `512K` tokens alongside `--vision` using remaining VRAM). |
| `--kv-grow on\|off` / `--no-kv-grow` | All commands | Elastic CUDA VMM KV allocation (default: `on`; env `SEPPIA_KV_GROW`). Maps `16K` tokens at boot and expands in `8K` slabs while shrinking/regrowing `moe-cache` slots with zero CUDA Graph recapture. |
| `--vision [auto\|on\|off\|PATH]` / `--no-vision` | All commands | Enable, disable, or point the ViT tower at an `mmproj-*.gguf` sidecar or Safetensors directory. |
| `--image-max-tokens N` | `serve` | Per-image cap on `40x40` vision tiles/tokens (default: `4096`); larger images downscale to fit. |
| `--max-image-tokens N` | `serve` | Total image-token cap across all images in a single request (default: `32768`). |
| `--max-images N` | `serve` | Max images accepted per request (default: `16`); extra attachments are dropped gracefully with a system note. |
| `--kv-host-budget SIZE\|auto\|off` | All commands | Pinned host-RAM KV prefix parking budget (`auto` sizes safely from available RAM). |
| `--kv-disk off\|auto\|DIR` / `--kv-disk-budget SIZE` | All commands | Optional NVMe disk spill tier behind host-RAM KV parking (`auto` uses `$SEPPIA_KV_DISK_DIR` or `~/.cache/seppia/kv`). |
| `--min-park-tokens N` | All commands | Minimum prompt length eligible for KV parking (default: `256`). |
| `--structured-outputs on\|off` / `--no-structured-outputs` | `serve` | Enforce OpenAI `response_format` (`json_object` / `json_schema`) via vendored XGrammar (default: `on`; `off` returns HTTP `400`). |

---

## 6. Planned / Roadmap Specs

- **[Continuous Batched Decode (`B > 1`), 3-Tier Prompt Caching & Cloud Provider Hosting](specs/batched_decode.md):** Approved architecture spec for unified paged KV (`B = 1..32`), RadixTree 3-tier prefix cache with exact multi-tenant isolation, and zero-regression `B = 1` speculative handoff.
