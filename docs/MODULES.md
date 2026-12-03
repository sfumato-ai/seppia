# Seppia · Module Map, File Names & Namespaces (Blueprint v4)

Modeled directly on `tela`: **1 folder = 1 static library** via `seppia_library()` (`GLOB CONFIGURE_DEPENDS`, header-only folders become `INTERFACE` targets using `INTERFACE` visibility, `*_120a.cu` filtered out of `seppia_kernels_moe` into a dedicated `CUDA_ARCHITECTURES 120a-real` / `CUDA_SEPARABLE_COMPILATION OFF` object library when CUDA Toolkit >= 12.8 and `sm_120a` is enabled; `SEPPIA_HAS_SM120A=1` is exported `PUBLIC` on `seppia_core_cuda` so both `seppia_gpu_cuda` and `seppia_kernels_moe` agree). Every `.h` file is 100% NVCC-free; `__device__`/PTX templates live strictly in `.cuh` (included only by `.cu`). Pure-host CUDA API wrappers compile as `.cpp` against `CUDA::cudart` (zero `nvcc` overhead). Calls go strictly downward — zero cycles.

---

## 1. Static-Library Dependency DAG

All CPU libraries link `seppia_core_host` (`perf.h` has zero `include/seppia/` deps; `convert.h`/`tensor.h`/`gguf.h` share header-only `weights::Storage`). `seppia_kernels_blas` (`CUDA::cublasLt`) is linked ONLY by `seppia_kernels_draft`, `seppia_kernels_vision`, `seppia_draft_cuda`, and `seppia_model_cuda` (never by `attn`, `dense`, `moe`, `control`, or `head`). All `*_cuda` and `seppia_kernels_*` targets link `seppia_core_cuda`.

```text
seppia (single CLI binary: src/cli)
  ├── seppia_serve (src/serve + generated web_ui.h)  [CUDA-free]
  │     ├── seppia_engine_host (src/engine/host)     [CUDA-free]
  │     │     ├── seppia_gpu_host (src/gpu/host)     [CUDA-free]
  │     │     ├── seppia_tier_host (src/tier/host)   [CUDA-free]
  │     │     ├── seppia_draft_host (src/draft/host) [CUDA-free: suffix index]
  │     │     ├── seppia_edit_host (src/edit/host)   [CUDA-free]
  │     │     └── seppia_weights (src/weights)       [CUDA-free]
  │     ├── seppia_text (src/text)                   [CUDA-free]
  │     └── seppia_image (src/image)                 [CUDA-free]
  ├── seppia_text
  ├── seppia_image
  └── seppia_engine_cuda (src/engine/cuda)           [CUDA .cpp: open_engine, session, validate]
        ├── seppia_engine_host
        ├── seppia_tier_cuda (src/tier/cuda)         [CUDA .cpp: hugepage DMA + event fence]
        ├── seppia_edit_cuda (src/edit/cuda)         [CUDA .cpp: single packed 16B-aligned DeviceBuffer]
        ├── seppia_gpu_cuda (src/gpu/cuda)           [CUDA .cpp: gpu::read() Facts; inherits SEPPIA_HAS_SM120A]
        └── seppia_model_cuda (src/model/cuda)       [CUDA .cpp: weights, state, decoder, prefill, graphs, spec, vision]
              ├── seppia_model_host (src/model/host) [CUDA-free: name_map, nvfp4_reorder]
              ├── seppia_draft_cuda (src/draft/cuda) [CUDA .cpp: DSpark + make.cpp]
              │     ├── seppia_draft_host
              │     ├── seppia_kernels_draft ──▶ seppia_kernels_blas
              │     └── seppia_kernels_blas
              ├── seppia_kernels_vision ──────────▶ seppia_kernels_blas
              ├── seppia_kernels_blas                [STATIC: blas.{h,cpp} -> CUDA::cublasLt]
              └── seppia_kernels_{attn,dense,moe,control,head}
                    ├── seppia_kernels_common        [INTERFACE: .cuh headers only]
                    └── seppia_core_cuda             [CUDA .cpp: check, stream, heap, arena, memory, graph, uploader]
                          └── seppia_core_host       [CUDA-free leaf: zero include/seppia/ deps]
```

**CPU-only build (`SEPPIA_ENABLE_CUDA=OFF`, preset `cpu-tests`):** builds every CUDA-free library (`seppia_core_host`, `seppia_weights`, `seppia_gpu_host`, `seppia_tier_host`, `seppia_draft_host`, `seppia_edit_host`, `seppia_model_host`, `seppia_text`, `seppia_image`, `seppia_engine_host`, `seppia_serve`) and all `tests/cpu/*.cpp` targets with zero `#ifdef SEPPIA_ENABLE_CUDA` hacks and zero CUDA headers. Each test links ONLY the library it tests.

---

## 2. Public Headers (`include/seppia/`, 100% NVCC-Free, 1:1 Namespace Bijection)

### Kernel-Safe POD Headers (Zero `<filesystem>`, `<string>`, `<vector>`, `<memory>`)
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/seppia/types.h` | `seppia` | `Stream`, `BasicDeviceSpan<Ptr>` (default `rows = 0`), `DeviceSpan`, `ConstDeviceSpan`, `lookup_name()`, `lookup_value()` |
| `include/seppia/arch.h` | `seppia::arch` | `k_layers`..`k_vocab_unpadded` (Inkling-2-Mini compile-time geometry) |
| `include/seppia/kv.h` | `seppia::kv` | `Format`, `Spec`, `CacheView` (plain C arrays, 16B-aligned base pointers), `spec()`, `is_low_bit()`, `blocks()`, `k_bytes()`, `v_bytes()`, `aux_bytes()`, `visit_bytes()`, `total_bytes()`, `name_of()`, `parse()` |
| `include/seppia/weights.h` | `seppia::weights` | `Container`, `Storage`, `DenseFormat`, `ExpertFormat`, `GateUpLayout`, `Dense` (`group_elems = 0`), `Expert`, `storage_bytes(type, row_elems, rows)`, `name_of()`, `parse_dense()`, `parse_expert()` |
| `include/seppia/gpu_facts.h` | `seppia::gpu` | `Facts` (`std::array<char, 128> name`, exact `cc == 120` `has_block_scaled_mma`, multi-CTA `has_clusters`, CUDA 12.8 `has_graph_conditionals`), `AttnPath`, `DenseM1Path`, `MoeDownPath`, `MoeMmaPath`, `PrefillGemmPath`, `SlidingPrefillPath`, `GatesRouterPath` (default `non_coop`), `L2HintMode`, `PdlMode`, `Paths` |
| `include/seppia/edit_visit.h` | `seppia::edit` | `AblationKind`, `Visit` (`<= 40 B`, `ablation_params` `[weight, offset, floor, detector_threshold]`) |

### Host-Only Seam Headers
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/seppia/weights_policy.h` | `seppia::weights` | `LayerOverrides` (`dense`, `wproj`, `wo`), `Policy` (`wproj[24]`, `wo[24]`, `w13_expert[24]`, `w2_expert[24]`), `parse_overrides()`, `resolve()`, `summarize()`, `hash()` |
| `include/seppia/gpu.h` | `seppia::gpu` | `Support`, `Preset`, `CtxMode`, `CtxLimit`, `PathOverrides`, `Precision`, `Overrides`, `Profile`, `read()`, `is_supported()`, `pick()`, `describe()`, `fit_ctx()`, `name_of()`, `parse()` |
| `include/seppia/edit.h` | `seppia::edit` | `Kind`, `name_of()`, `Settings`, move-clearing `Plan` (`hash`, `attn[48]`, `mlp[48]`), `load()` |
| `include/seppia/draft.h` | `seppia::draft` | `Kind`, `Mode`, `Settings`, `Proposal` (`max_tokens`, `host_count`, `logits_stride_elems` % 4 == 0, fixed-address lifetime), `SharedWeights`, `Drafter` (`proposal_buffers()`, `fingerprint_hash()`, `advance()`, `finish_round()`), `name_of()`, `parse()`, `make()` |
| `include/seppia/tier.h` | `seppia::tier` | `Kind`, `Location`, `HostMode`, `Fingerprint` (serialized field-by-field), `Entry`, `Meta`, `PrefixMatch`, `Usage`, `Stats`, `Settings`, `Store` (D2H/H2D `cuda::Event` + `cudaStreamWaitEvent` + `restore_bytes` sync + full-entry strict-prefix), `make()` |
| `include/seppia/engine.h` | `seppia` | `CancelToken`, `Sampling`, `PromptImage`, `Prompt`, `ReuseMode`, `FinishReason`, `name_of()`, `GenerateStats`, `LiveStats`, `Options`, `Engine`, `open_engine()` |

---

## 3. Source Tree (`src/`, 1 Folder = 1 Static Library, Zero Stutter)

### `src/core/host/` — `seppia_core_host` (100% CUDA-free leaf, zero `include/seppia/` deps in `perf.h`)
| File | Namespace | One-Line Job |
|---|---|---|
| `check.h` | `seppia` | `SEPPIA_UNREACHABLE()`, `SEPPIA_CHECK()` host boundary invariant macros |
| `convert.h` | `seppia` | Exact `bf16_to_f32`, `f32_to_bf16`, `f16_to_f32`, `f32_to_f16` (uses unified `weights::Storage` — no duplicate `DType`) |
| `math.h` | `seppia::math` | `align_up()`, `ceil_div()`, `splitmix64()` |
| `parse.h` | `seppia::parse` | `fail()`, `ascii_lower()`, `named()`, `name_of()`, `bytes()` |
| `bump.h` | `seppia` | Dual-pass `Bump::measure()` / `over()` / `fork()` / `take_max()` |
| `layout.h`, `layout.cpp` | `seppia::layout` | `Slot`, `Placement`, `pack_slots()` greedy largest-first lifetime interval packer |
| `log.h`, `log.cpp` | `seppia::log` | Atomic single-`fwrite` structured `<word> key=value` stderr logger + `spdlog` init |
| `perf.h`, `perf.cpp` | `seppia::perf` | Zero-seam `[seppia:perf]` telemetry `Gate`/`Summary`/`State` (incl. `moe_mma` guard) + header-only NVTX3 `Range` |
| `os.h`, `os.cpp` | `seppia::os`, `seppia::env` | `MappedFile` (RAII `mmap`), `read_file()`, `ram_total_bytes()`, `ram_available_bytes()`, `is_tty_stdout()`, `env::{str,integer,integer_or,floating,floating_or,flag}` |
| `tensor.h`, `tensor.cpp` | `seppia` | Lean non-owning `Tensor` view (`data`, `weights::Storage`, `ne[4]`, `ndim`, `numel()`, `bytes()`, `ptr<T>()`) |
| `safetensors.h`, `safetensors.cpp` | `seppia::safetensors` | Zero-copy mmap `File` + sharded `Bundle` (`index.json`) with transparent `string_view` lookup |
| `gguf.h`, `gguf.cpp` | `seppia::gguf` | Model-agnostic GGUF v3 zero-copy mmap `File` (13 KV types, alignment default 32, row-checked offsets, `ggml_type` 40 -> `nvfp4_ggml`) |
| `checkpoint.h`, `checkpoint.cpp` | `seppia::checkpoint` | Unified `Bundle` over Safetensors or GGUF exposing `find()`, `require()`, `read_bytes()`, `read_f32()` |

### `src/core/cuda/` — `seppia_core_cuda` (100% `.cpp`, zero `nvcc`, single `seppia::cuda` namespace)
| File | Namespace | One-Line Job |
|---|---|---|
| `check.h` | `seppia::cuda` | `CUDA_CHECK()`, `check()`, semantic cold-path drains `sync_download()`, `sync_setup()`, `sync_diagnostic()`, `drain_teardown()` |
| `stream.h` | `seppia::cuda` | RAII `OwnedStream` and `Event` (`cudaEventDisableTiming`) |
| `heap.h`, `heap.cpp` | `seppia::cuda` | CUDA VMM `Heap` querying `cuMemGetAllocationGranularity(MINIMUM)` + VA pre-reservation |
| `arena.h`, `arena.cpp` | `seppia::cuda` | Single-allocation `Arena` consuming `layout::pack_slots()` |
| `memory.h`, `memory.cpp` | `seppia::cuda` | RAII `DeviceBuffer`, `PinnedHost`, `MappedHost`, budget-checked `try_pin()` (stream-ordered async ops only) |
| `graph.h`, `graph.cpp` | `seppia::cuda` | RAII `Graph` + CUDA 12.8 conditional `SWITCH` node handles (`capture()`, `launch(stream)`, move-only) |
| `uploader.h`, `uploader.cpp` | `seppia::cuda` | Batched `Uploader` (2×64 MiB pinned bounce buffers + 4-thread `pread` pool for Safetensors & GGUF) |

### Seam Modules (`weights/`, `gpu/`, `tier/`, `draft/`, `edit/`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/weights/policy.cpp` | `seppia_weights` [CPU] | `seppia::weights` | `parse_overrides()`, `resolve()`, `summarize()`, `hash()` |
| `src/gpu/host/profile.cpp` | `seppia_gpu_host` [CPU] | `seppia::gpu` | Pure CPU `is_supported()`, `pick()`, `describe()`, `fit_ctx()` |
| `src/gpu/cuda/device.cpp` | `seppia_gpu_cuda` [CUDA `.cpp`] | `seppia::gpu` | `gpu::read()` querying all `Facts` once at startup (exact `cc == 120` `SEPPIA_HAS_SM120A`, cluster size `>= 2`, CUDA 12.8 `SWITCH`) |
| `src/tier/host/{slab,disk}.{h,cpp}` | `seppia_tier_host` [CPU] | `seppia::tier` | `Slab` first-fit gap allocator, LRU eviction, prefix matching, and NVMe disk KV parking tier |
| `src/tier/cuda/{host_ram.cpp,make.cpp}` | `seppia_tier_cuda` [CUDA `.cpp`] | `seppia::tier` | `HostRam` (2 MiB hugepage pinned slab + per-entry `cuda::Event` fence + optional `spill_tier`) & `tier::make()` |
| `src/draft/host/{shared.h}` | `seppia_draft_host` [CPU `INTERFACE`] | `seppia::draft` | CPU-testable draft helpers & future n-gram table |
| `src/draft/cuda/{dspark.h,dspark.cpp,make.cpp}` | `seppia_draft_cuda` [CUDA `.cpp`] | `seppia::draft` | `Dspark` drafter (bucketed graphs, preallocated pinned `note_prompt`, `dspark-*.gguf`) & `draft::make()` |
| `src/edit/host/{parser.h,parser.cpp}` | `seppia_edit_host` [CPU] | `seppia::edit` | Pure CPU parser for ablation (plain/gated/detected) + steering safetensors + `hash` |
| `src/edit/cuda/load.cpp` | `seppia_edit_cuda` [CUDA `.cpp`] | `seppia::edit` | `edit::load()` uploading packed 16B-aligned edits into one `DeviceBuffer` |

### `src/kernels/` — Pure Compute Primitives (Zero Alloc, Zero Sync, Zero Mutable `__device__` Mailboxes)
Every kernel header exposes a `Workspace` struct + CPU-callable `WorkspaceBytes { scratch_bytes, counter_bytes } workspace_bytes(const gpu::Facts&, const gpu::Paths&, ...)` so transient scratch packs with phase lifetimes while persistent zero-initialized atomic CTA counters get non-aliasing `[0, ∞)` lifetime in `layout::pack_slots()`.
| Subfolder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `common/{pdl,mma,convert,fp8x,l2,quant_blocks}.cuh` | `seppia_kernels_common` [`INTERFACE`] | `seppia::kernels` | Unified PDL (`pdl_wait_fenced`), MMA (`m16n8k16`/`ldmatrix`/`movmatrix`), BF16/INT8 converts, per-arch FP8, L2 hints, shared GGUF K-quant block decoders |
| `blas/{blas.h,blas.cpp}` | `seppia_kernels_blas` [CUDA `.cpp`] | `seppia::kernels::blas` | ONE cached cuBLASLt `Plan` cache + `gemm()` + `check()` (`CUDA::cublasLt` linked here only) |
| `attn/{attn.h,common.cuh,kv_codec.cuh,decode_m1.cu,decode_tc.cu,decode_lb.cu,prefill.cu,prefill_lb.cu,dispatch.cpp}` | `seppia_kernels_attn` | `seppia::kernels::attn` | Seam 2: BF16/FP8 decode & prefill FlashAttention + ALL low-bit KV decode, pack, and prefill codecs |
| `dense/{dense.h,weight_tile.cuh,gemv.cu,dequant.cu,mix.cu,gates.cu,router.cu,rows.cu}` | `seppia_kernels_dense` | `seppia::kernels::dense` | Seam 5: `WeightTile<Fmt>` (`BlockState` + `k_has_row_scale` + `dot8`) decode GEMV/proj/head, `dequant_rows()`, `mix` (fused ablation+steer), `gates`, `router`, `embed`, prefill row ops |
| `moe/{moe.h,up.cu,down.cu,route.cu,wgemm.cu}` (+ optional `{up,down,wgemm}_120a.cu`) | `seppia_kernels_moe` | `seppia::kernels::moe` | Seam 5: decode `up`/`down`, prefill `route`, and grouped `wgemm` for ALL expert formats |
| `control/{control.h,ops.cu}` | `seppia_kernels_control` | `seppia::kernels::control` | Pipelined width-1 chain advance/undo, verify rollback, CUDA conditional switch ops |
| `draft/{draft.h,device.cuh,rng.cuh,shortlist.h,block.cu,attention.cu,markov.cu,accept.cu,fold.cu}` | `seppia_kernels_draft` | `seppia::kernels::draft` | DSpark kernels (using `common/convert.cuh` + `blas/blas.h`) |
| `head/{head.h,pruned_unembed.h,select.cu,radix.cu,pruned_unembed.cu}` | `seppia_kernels_head` | `seppia::kernels::head` | Vectorized `argmax`, exact Tensor Core pruned unembed, top-k/top-p radix sampling, Gumbel-max |
| `vision/{vision.h,vision.cu}` | `seppia_kernels_vision` | `seppia::kernels::vision` | ViT patchify, 2D RoPE, LayerNorm, GELU, tile merge (uses `blas/blas.h`) |

### `src/model/` — Concrete `inkling2_loop` Runtime (100% `.cpp`, Zero `nvcc`!)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/model/host/{name_map,nvfp4_reorder,qcache}.{h,cpp}` | `seppia_model_host` [CPU] | `seppia::model`, `seppia::qcache` | `inkling2_loop` GGUF validation, canonical ↔ Safetensors ↔ GGUF ↔ GPTQ key maps, bit-exact NVFP4 re-order, and on-disk quantized weight cache |
| `src/model/cuda/{data.h,workspace.h,weights.cpp,state.cpp,decoder.cpp,prefill.cpp,graphs.cpp,spec.cpp,vision.h,vision.cpp}` | `seppia_model_cuda` [CUDA `.cpp`] | `seppia::model` | `Weights`/`Layer`/`State`/`Buffers`, explicit `Workspace` (disjoint prefill/checkpoint/commit borrow slices + persistent `[0, ∞)` CTA counters), streamed weight load, 48-visit decode & chunked prefill, fixed `[4]` decode graphs, speculative loop, ViT |

### `src/text/`, `src/image/`, `src/engine/`, `src/serve/`, `src/cli/`, `web/`
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/text/{unicode,pyjson,jinja,tokenizer,chat}.{h,cpp}` | `seppia_text` [CPU] | `seppia::text` | Transparent `string_view` BPE tokenizer (+ GGUF embedded loader), Jinja templates, O(1) incremental `StreamParser`, `pyjson` |
| `src/image/{image.h,image.cpp,resize.cpp,stb_image_impl.cpp}` | `seppia_image` [CPU] | `seppia::image` | PNG/JPEG/GIF/BMP/WebP decode (ARM64-safe `libwebp` config), fast RGB `memcpy`, alpha checkerboard, flat box-filter resize, content-hash token IDs |
| `src/engine/host/{options,scheduler,fake}.{h,cpp}` | `seppia_engine_host` [CPU] | `seppia` | Single `Options` parser (only non-CLI `getenv` site), FIFO `Scheduler` (`CancelToken` cancellation), `FakeEngine` |
| `src/engine/cuda/{session.h,session.cpp,live.cpp,validate.h,validate.cpp}` | `seppia_engine_cuda` [CUDA `.cpp`] | `seppia` | 4-tier prefix reuse + `tier::Store` parking, `[seppia:perf]` emit, `open_engine()`, and `validate` logits driver |
| `src/serve/{http,openai,chat}.{h,cpp}`, `web/index.html` → `${CMAKE_BINARY_DIR}/generated/serve/web_ui.h` | `seppia_serve` [CPU] | `seppia::serve` | OpenAI `/v1/chat/completions` (zero-copy `prompt_ids` move), `/health`, `/v1/models`, `GET /v1/stats`, `GET /` seppia chat UI (generated via `${CMAKE_COMMAND} -P` and listed in `seppia_serve` `SOURCES` for Ninja safety) |
| `src/cli/{args,banner,bench_suite}.{h,cpp}`, `commands.h`, `{main,serve,bench,validate}.cpp` | `seppia` [CLI bin] | `seppia::cli`, `seppia::bench` | Unified `seppia` binary (`serve | bench | validate`), `llm-serving-bench v3.3` runner, `std::variant` `ArgParser`, ochre TTY banner |

---

## 4. Test Layout (`tests/<tier>/<target>_<name>.cpp`, Target-Scoped Linking)

Tiny helper-only library `seppia_test_support` (assertion macros + timing, no `main()` — every test TU defines `int main()`) links per test. All GPU tests (`l0` & `l1`) set `RESOURCE_LOCK gpu` and `SKIP_RETURN_CODE 77` (skip cleanly on GPU-less hosts or when `SEPPIA_MODEL_PATH` is unset); `-fno-fast-math -ffp-contract=off` is scoped strictly to L0 oracle TUs.
- **`tests/cpu/`** (`ctest -L cpu`, 22 tests, zero CUDA):
  `design_headers`, `core_parse_math`, `core_safetensors`, `core_gguf`, `core_layout_pack`, `weights_policy`, `gpu_profile`, `kv_math`, `tier_host`, `disk_tier`, `edit_parser`, `model_name_map`, `model_nvfp4_reorder`, `qcache`, `text_pyjson`, `text_tokenizer`, `text_stream`, `image_decode`, `engine_options`, `engine_scheduler`, `serve_stats_http`, `bench_suite`.
- **`tests/l0/`** (`ctest -L l0`, 10 tests, GPU synthetic + FP64 oracles + bit-lock hashes):
  `kernels_dense_gemv`, `kernels_moe_experts`, `kernels_attn_decode`, `kernels_attn_lb`, `kernels_attn_prefill`, `kernels_head_sample`, `kernels_pruned_unembed`, `kernels_draft_block`, `kernels_vision_vit`, `kernels_bitlock`.
- **`tests/l1/`** (GPU + model weights):
  `model_layer`, `model_reuse`, `model_decode_graph` (eager vs graphed bit-identity via `Options::use_cuda_graphs`), `model_prefill`, `model_drafter`, `model_vision`.

---

## 5. CLI Serving Reference (`seppia serve` / `bench` / `validate`)

```bash
# 512K context + vision tower + DSpark drafter + pinned-RAM/NVMe KV parking on 24 GB GPUs
seppia serve /path/to/Inkling-2-Mini \
  --quant dense=int8,kv=k8v4,vision=int8 \
  --ctx auto --vision --spec \
  --kv-host-budget auto --kv-disk-dir /tmp/seppia-kv --kv-disk-budget 64G
```

| Flag | Scope | Behavior |
|---|---|---|
| `--quant COMP=FMT[,...]` | All commands | Unified repeatable quantization spec (`dense=<fmt>`, `kv=<fmt>`, `vision={auto,bf16,fp8,int8}`). Legacy `--dense` and `--kv` flags are rejected. |
| `--ctx N\|auto` | All commands | Fixed context size or `auto` (`auto` fits up to `512K` tokens alongside `--vision` using remaining VRAM). |
| `--vision` / `--no-vision` | All commands | Enable or disable the ViT tower; `--vision-path` loads an optional `mmproj-*.gguf` sidecar. |
| `--image-max-tokens N` | `serve` | Per-image cap on `40x40` vision tiles/tokens (default: `4096`); larger images downscale to fit. |
| `--max-image-tokens N` | `serve` | Total image-token cap across all images in a single request (default: `32768`). |
| `--max-images N` | `serve` | Max images accepted per request (default: `16`); extra attachments are dropped gracefully with a system note. |
| `--kv-host-budget SIZE\|auto\|off` | All commands | Pinned host-RAM KV prefix parking budget (`auto` sizes safely from available RAM). |
| `--kv-disk-dir DIR` / `--kv-disk-budget SIZE` | All commands | Optional NVMe disk spill tier behind host-RAM KV parking. |
| `--min-park-tokens N` | All commands | Minimum prompt length eligible for KV parking (default: `256`). |
