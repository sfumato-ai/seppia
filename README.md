<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="seppia: bare-metal C++20 and CUDA inference engine" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
Bare-metal C++20 and CUDA inference engine for Inkling-2-Mini and Qwen4-35B-A3B
</h3>

<p align="center">
| <a href="#about"><b>About</b></a> | <a href="#build"><b>Build</b></a> | <a href="#usage"><b>Usage</b></a> | <a href="#modes-and-caches"><b>Modes &amp; Caches</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#documentation"><b>Docs</b></a> | <a href="#references"><b>References</b></a> |
</p>

---

> [!WARNING]
> **Super early beta.** `seppia` is under rapid active development. Expect bugs, rough edges, and breaking CLI or cache format changes.

## About

`seppia` is a single-binary C++20 and CUDA inference engine with zero Python runtime dependencies. It runs natively on Linux and Windows across Ampere (`sm_86`, RTX 3090), Ada (`sm_89`, RTX 4090), and Blackwell (`sm_120a`, RTX 5090 / RTX PRO 6000) GPUs, and fits 1,000,000+ native context tokens on a single 24 GB card. Sibling project: [sfumato-ai/tela](https://github.com/sfumato-ai/tela).

Supported models:

- **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (Safetensors `NVFP4 + MXFP8` MoE): [DSpark](https://arxiv.org/abs/2607.05147), [DFlash2](https://github.com/z-lab/dflash), and [SuffixDecoding](https://arxiv.org/abs/2411.04975) speculation, streaming W8A16 vision at 0.00 MiB permanent VRAM, and [SealKV](https://arxiv.org/abs/2612.02036) up to 1,400,000 context tokens on 24 GB.
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (split GGUF such as [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)): 4-branch Hyper-Connections, Zero-Stall Hugepage 20.5B per-layer embeddings at 0.00 GiB VRAM, 30 Gated DeltaNet layers, 10 Query-Sparse Attention layers with native sparse prefill and SealKV up to 1,048,576 context tokens on 24 GB, 256-expert MoE with `Q8_1 + __dp4a` kernels, and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) speculation.

Four commands are built into the binary: `seppia serve` (OpenAI-compatible HTTP/SSE server and embedded chat UI), `seppia bench` (`llm-serving-bench v3.3` and throughput sweeps), `seppia validate` (logit and greedy path verification), and `seppia suffix-build` (offline `mmap` Tier-2 suffix corpus builder).

<p align="center">
  <img alt="seppia streaming Inkling-2-Mini at 455.5 tok/s in 1x real-time on RTX 4090" src="docs/assets/seppia-demo-455tps.gif" width="100%">
</p>

<p align="center">
  <sub>1x real-time capture on a single RTX 4090: 460 tokens in 1.01 s at 455.5 tok/s, 40 ms TTFT, 4.34 tok/round, 21.5 GiB VRAM, 500K context. <a href="docs/assets/seppia-demo-455tps.mp4">Full 60 FPS MP4</a>.</sub>
</p>

## Highlights

- **Zero register spills:** `STACK:0 LOCAL:0` across all compiled `sm_86` and `sm_89` kernels verified via `cuobjdump`, with native Blackwell `sm_120a` block-scaled MMA and Programmatic Dependent Launch paths.
- **Native 1M+ context on 24 GB:** [SealKV](https://arxiv.org/abs/2612.02036) trellis KV compression (`seal2`, `seal3`, `seal4`) and [TurboQuant](https://arxiv.org/abs/2504.19874) (`tq4`, `tq3`) fit `1,048,576` tokens on `Qwen4-35B-A3B` (2/2 needle recall at 1,009K depth) and up to `1,400,000` tokens on `Inkling-2-Mini`.
- **Zero-Stall Hugepage PLE:** `Qwen4-35B-A3B` streams its 20.5B per-layer embedding table from hugepage host RAM asynchronously behind layer 0 (`0.00 GiB` VRAM).
- **Speculative decoding:** unified 8-token verification supporting `DFlash2` block-diffusion drafters, `DSpark`, Tier-1 live and Tier-2 `mmap` suffix trees, and hybrid mode.
- **Fast startup and caching:** quantized dense weight cache (`--qcache-dir`), automatic GPU KV prefix reuse, pinned host-RAM KV parking, and optional NVMe KV spill.

## Build

Requirements: CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 12.4+ (CUDA 12.8+ for conditional graph capture, CUDA 13.0+ for Blackwell `sm_120a`). Python is only used by optional test and lint scripts, never by the engine binary.

```bash
git clone https://github.com/sfumato-ai/seppia.git
cd seppia

# Single-architecture build: sm86 (RTX 3090), sm89 (RTX 4090), sm120 (RTX 5090 / Blackwell)
cmake --preset sm89
cmake --build --preset sm89 -j

# Multi-architecture build for sm_86, sm_89, and sm_120
cmake --preset dev
cmake --build --preset dev -j

# CPU unit tests without CUDA or a GPU
cmake --workflow --preset cpu-tests
```

Prebuilt portable Linux and Windows binaries are published on [GitHub Releases](https://github.com/sfumato-ai/seppia/releases).

## Usage

### Qwen4-35B-A3B

Download the split GGUF checkpoint and optional [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter:

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./Qwen4-35B-A3B/UD-IQ4_XS
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B/DFlash2
```

Serve with DFlash2 speculation on a 24 GB GPU:

```bash
./build/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --ctx 262144 --port 8003
```

Serve with full `1,048,576` (1M) native context on a single 24 GB RTX 4090 or RTX 3090:

```bash
./build/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter none --quant kv=seal2 --embed-host --ctx 1048576 --port 8003
```

### Inkling-2-Mini

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini

# Serve with Hybrid DSpark + SealKV on 24 GB
./build/seppia serve ./Inkling-2-Mini \
  --drafter hybrid --quant kv=seal2,dense=int8 --ctx 524288 --port 8003

# Serve with DFlash2 drafter
./build/seppia serve ./Inkling-2-Mini \
  --drafter dflash2 --drafter-path ./Inkling-2-Mini-DFlash2 \
  --quant kv=seal2,dense=int8 --ctx 262144 --port 8003
```

## Modes and Caches

### Memory Tiers and Caches

| Cache or Tier | CLI Flag | Storage | Role |
|---|---|---|---|
| Quantized dense weight cache | `--qcache-dir DIR`, `--no-qcache` | Local disk | Skips re-quantizing dense weights on boot |
| GPU KV prefix reuse | Enabled automatically | GPU VRAM | Reuses matching prompt prefixes across turns |
| Pinned host-RAM KV parking | `--kv-host-budget SIZE\|auto\|off` | Pinned host RAM | Parks inactive conversation KV caches off GPU |
| NVMe disk KV spill | `--kv-disk-dir DIR --kv-disk-budget SIZE` | Local NVMe | Optional cold tier for evicted parked KV sessions |
| Tier-2 suffix corpus | `--suffix-corpus PATH` | Read-only `mmap` | Cross-session suffix index built by `seppia suffix-build` |
| Host-pinned embedding & PLE | `--embed-host`, `--no-embed-host` | Hugepage host RAM | Keeps token embeddings and Qwen4 PLE off VRAM (`0.00 GiB`) |
| Streaming vision weights | `--vision --quant vision=int8` | Pinned host RAM | Ping-pong streaming keeps permanent vision VRAM at `0.00 MiB` |

### Per-Component Quantization Formats

| Component | Supported `--quant` Formats | Notes |
|---|---|---|
| `dense` | `bf16`, `fp8`, `int8`, `int4`, `q4_0`, `q5_0`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_nl`, `iq4_xs`, `mxfp4` | Default `int8` on `sm_86`/`sm_89`, `fp8` on `sm_120`; GGUF tensors stay native |
| `kv` | `bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`, `seal4`, `seal42`, `seal3`, `seal2` | `tq*` use Gaussian Lloyd-Max; `seal*` use CPTC L=10 trellis coding |
| `vision` | `auto`, `bf16`, `fp8`, `int8` | 128-group W8A16 streaming encoder with FP32 TwoSum LayerNorm |

Run `seppia <command> --help` for the complete flag reference.

## Documentation

- [Architecture Design](DESIGN.md)
- [Module Map](docs/MODULES.md)
- [SealKV Architecture and Benchmarks](docs/sealkv.md)
- [Hardware Roofline Ceilings](docs/ceilings.md)
- [Performance Engineering & `perf_lint`](docs/PERF_ENGINEERING.md)
- [Coding Style](docs/CODING_STYLE.md)

## References

| Work | Link | Role in `seppia` |
|---|---|---|
| Qwen4-35B-A3B | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Hybrid GDN + QSA + 4-branch HC + 20.5B PLE MoE model |
| Qwen4 DFlash2 | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 5-layer causal block-diffusion drafter for Qwen4-35B-A3B |
| Inkling-2-Mini | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Target MoE multimodal model and DSpark drafter |
| DFlash2 | [z-lab/dflash](https://github.com/z-lab/dflash) | Parallel block-diffusion speculative decoding architecture |
| SealKV | [arXiv:2612.02036](https://arxiv.org/abs/2612.02036) | CPTC L=10 trellis-coded `seal4`, `seal42`, `seal3`, and `seal2` KV codecs |
| TurboQuant | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) | Rotated Gaussian Lloyd-Max `tq4` and `tq3` KV codecs |
| DSpark | [arXiv:2607.05147](https://arxiv.org/abs/2607.05147) | Semi-autoregressive parallel block drafter with Markov head |
| SuffixDecoding | [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) | Tier-1 live and Tier-2 `mmap` suffix tree and hybrid speculation |
| FlashAttention-2 | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Single-launch tiled attention for prefill and vision encoder |
| llama.cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF container format and quant block compatibility |
| tela | [sfumato-ai/tela](https://github.com/sfumato-ai/tela) | Sibling C++20 and CUDA video and image inference engine |

---

## Benchmarks

All numbers below were measured directly on local idle NVIDIA **RTX 4090 (24 GB, `sm_89`)** and **RTX 3090 (24 GB, `sm_86`, 300 W)** GPUs using `seppia bench` (`llm-serving-bench v3.3`, `tokens=256`, temperature `0.0`, CUDA Graphs enabled).

Metric key: **tok/s** is decode throughput in tokens per second (higher is better); **tok/verify** is average accepted tokens per target verification pass (higher is better); **TTFT** is median time to first token (lower is better).

### Qwen4-35B-A3B (`UD-IQ4_XS`, `kv=seal2`, `--embed-host`)

Measured with `0.00 GiB` PLE VRAM at `ctx=65,536` (`short` + `code`, 5 prompts per category, `--effort none` unless noted) and `ctx=1,048,576` for native 1M context.

#### RTX 4090 (24 GB, `sm_89`)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 20.31 GB | 8.4 s | 183.1 tok/s | 184.3 tok/s | 182.3 tok/s | 182.8 tok/s |
| `DFlash2` (`--effort none`) | 21.34 GB | 9.2 s | 154.9 tok/s (1.90) | 173.6 tok/s (2.25) | **280.7 tok/s** (3.60) | **307.3 tok/s** (3.86) |
| `DFlash2` (`--effort low`) | 21.34 GB | 9.7 s | **185.2 tok/s** (2.28) | 177.7 tok/s (2.22) | — | **338.9 tok/s** (4.23) |

- **Native 1M context on one 24 GB RTX 4090 (`--ctx 1048576`, `kv=seal2`, QSA sparse prefill):** boots in `7.8 s` (`23.66 GB` VRAM), passes `2/2` needle-in-a-haystack retrieval at `1,009,499` and `1,009,494` tokens (`25%` and `75%` depth), and decodes at `97.5` to `100.9 tok/s` at full 1M depth (`100.1 tok/s` at 256K depth).

#### RTX 3090 (24 GB, `sm_86`, 300 W)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 20.65 GB | 4.8 s | **123.3 tok/s** | **122.1 tok/s** | 121.0 tok/s | 120.5 tok/s |
| `DFlash2` (`--effort none`) | 21.68 GB | 5.0 s | 71.8 tok/s (1.91) | 80.1 tok/s (2.26) | **129.0 tok/s** (3.53) | **130.7 tok/s** (3.59) |

- **Native 1M context on one 24 GB RTX 3090 (`--ctx 1048576`, `kv=seal2`):** boots in `4.8 s` (`24.01 GB` VRAM) and decodes at `118.5` to `122.3 tok/s`.

---

### Inkling-2-Mini (`NVFP4 + MXFP8`, `kv=seal2,dense=int8`, `ctx=262,144`)

Measured on `short` + `code` (5 prompts per category) with warm quantized dense cache.

#### RTX 4090 (24 GB, `sm_89`)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 19.60 GB | 6.3 s | 208.6 tok/s | 208.1 tok/s | 206.3 tok/s | 208.0 tok/s |
| `DSpark` (`--drafter hybrid`) | 20.11 GB | 4.7 s | **248.3 tok/s** (1.82) | 308.8 tok/s (2.59) | 310.6 tok/s (2.47) | 331.1 tok/s (2.81) |
| `DFlash2` (`--drafter dflash2`) | 20.34 GB | 4.5 s | 239.4 tok/s (2.99) | **388.5 tok/s** (4.99) | **328.4 tok/s** (4.10) | **407.4 tok/s** (5.17) |

#### RTX 3090 (24 GB, `sm_86`, 300 W)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 19.95 GB | 17.1 s | 162.7 tok/s | 161.1 tok/s | 159.2 tok/s | 159.5 tok/s |
| `DSpark` (`--drafter hybrid`) | 20.45 GB | 8.5 s | **198.6 tok/s** (1.85) | **237.2 tok/s** (2.55) | **241.0 tok/s** (2.50) | **255.4 tok/s** (2.80) |

#### SealKV Long-Context Capacity on RTX 4090 (`Inkling-2-Mini`, `dense=int8`)

| Configuration | Context Limit | Peak VRAM | Free VRAM | Measured Throughput |
|---|---:|---:|---:|---|
| `seal2` + Hybrid DSpark + Vision `int8` | 1,048,576 | 22,969 MiB | 1,595 MiB | 263.1 tok/s @ 4K, 186.8 @ 224K, 108.5 @ 802K |
| `seal2` plain `--ctx 1400000` | 1,400,000 | 23,911 MiB | 653 MiB | 12,762.5 tok/s prefill, 187.5 tok/s @ 4K |
| `seal3` plain `--ctx 1000256` | 1,000,256 | 23,975 MiB | 589 MiB | 12,761.9 tok/s prefill, 187.8 tok/s @ 4K |

Full codec quality tables and long-context curves live in [docs/sealkv.md](docs/sealkv.md).

## License

Built by Sfumato AI at [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia). Repository license terms are pending public release; model weights remain subject to their upstream licenses.
