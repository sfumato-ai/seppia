<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="sfumato seppia: bare-metal C++20 and CUDA LLM inference engine" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
Bare-metal C++20 and CUDA LLM inference for Qwen4-35B-A3B and Inkling-2-Mini — Native NVFP4, Official FP8, GGUF, and EXL3 at hardware speed
</h3>

<p align="center">
| <a href="#about"><b>Why seppia</b></a> | <a href="#quickstart"><b>Quickstart</b></a> | <a href="#memory-and-kv-precision"><b>Memory &amp; KV Precision</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#serving-features"><b>Serving</b></a> | <a href="#build"><b>Build</b></a> | <a href="docs/CLI.md"><b>CLI Reference</b></a> | <a href="#references--credits"><b>References</b></a> | <a href="#license"><b>Enterprise &amp; License</b></a> |
</p>

---

> [!WARNING]
> **Super early beta.** `seppia` is under active development. Expect rough edges and breaking CLI changes.

<p align="center">
  <b>Anthropic has banned us for developing this, so we are now using Gemini Neon.</b>
</p>

<p align="center">
  <img alt="Anthropic account ban email" src="docs/assets/anthropic-ban.jpeg" width="320">
</p>

## About

**You should not need a $30,000 datacenter GPU or a Python stack to run frontier MoEs at hardware speed.**

`seppia` is a single-binary C++20 and CUDA inference engine for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (ModelOpt [NVFP4](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4), Official Hugging Face [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), GGUF, Safetensors, and native [EXL3](https://github.com/turboderp-org/exllamav3)) and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (official Safetensors and community `llama.cpp` `inkling2_loop` GGUFs). It streams Qwen4's 20.5B n-gram table from host RAM at `0.00 GiB` VRAM, packs flexible KV precision from lossless `bf16` and `fp8` down to 2-bit [SealKV](https://arxiv.org/abs/2612.02036), and accelerates decoding with built-in Native MTP, [DFlash2](https://github.com/z-lab/dflash), and [DSpark](https://arxiv.org/abs/2607.05147) drafters behind native OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), and built-in chat UI endpoints.

Prebuilt Linux and Windows releases target RTX 3090 `sm_86`, RTX 4090 `sm_89`, and Blackwell `sm_120`/`sm_120a` (`cu134` with L2 cache hints + `cu128` fallback). Sibling project: [sfumato-ai/tela](https://github.com/sfumato-ai/tela).

> [!IMPORTANT]
> **Commercial & Enterprise Licensing (`BUSL-1.1`):** Free for personal, academic, evaluation, and commercial use under **$1M** in revenue/funding. Running `seppia` in production at **>= $1M**, offering a **hosted inference API**, or need **custom MoE / quantization kernels**?
> **[Book a 15-min licensing call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license)** · **[enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com)** · [Enterprise Licensing](ENTERPRISE.md) · [BUSL-1.1](LICENSE)

<p align="center">
  <img alt="seppia streaming Qwen4-35B-A3B UD-IQ4_XS with DFlash2 and live telemetry HUD at 804.2 tok/s in 1x real-time on one 24 GiB RTX 4090" src="docs/assets/seppia-demo-qwen4-1m-804tps-41ms.gif" width="100%">
</p>

<p align="center">
  <sub>1x real-time capture on one 24 GiB RTX 4090: Qwen4-35B-A3B UD-IQ4_XS + DFlash2 + W4A8 Vision in 20.6 GiB VRAM — 8,115 tokens in 10.13 s at 804.2 tok/s live chat, 41 ms TTFT. <a href="docs/assets/seppia-demo-qwen4-1m-804tps-41ms.mp4">Full MP4</a>.</sub>
</p>

---

## Quickstart

### 1. Install or build `seppia`

Prebuilt Linux and Windows releases ship as multi-arch fatbins for `sm_86`, `sm_89`, and `sm_120` in two CUDA builds: `cu134` (CUDA 13.0+ driver, L2 cache hints on) and `cu128` (CUDA 12.8+ driver fallback). The installers inspect `nvidia-smi` and pick the matching build automatically.

```bash
# Linux (x86_64)
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/seppia/main/install.sh | sh

# Windows (x86_64, PowerShell)
irm https://raw.githubusercontent.com/sfumato-ai/seppia/main/install.ps1 | iex
```

Optional environment variables: `SEPPIA_CUDA` (`cu134` or `cu128`, or pass `--cuda` / `-Cuda`), `SEPPIA_VERSION` (default `latest`), and `SEPPIA_INSTALL_DIR` (default `~/.local` on Linux, `%LOCALAPPDATA%\seppia` on Windows).

<details>
<summary><strong>Build from source or download manually</strong></summary>

Download `seppia-linux-x86_64-cu134.tar.gz` or `seppia-windows-x86_64-cu134.zip` (CUDA 13.0+ driver), or the `-cu128` archives (CUDA 12.8+ driver), from [GitHub Releases](https://github.com/sfumato-ai/seppia/releases/latest).

Building from source requires CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 12.4+ (`sm_120a` requires CUDA 12.8+, L2 cache hints require CUDA 13.4+):

```bash
git clone https://github.com/sfumato-ai/seppia.git && cd seppia
cmake --preset sm89 && cmake --build --preset sm89 -j   # presets: sm86 (3090), sm89 (4090), sm120 (5090/PRO 6000)
```

</details>

### 2. Native ModelOpt NVFP4 (RTX 5090 / Blackwell) & Official FP8

`seppia` natively loads ModelOpt [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4) with Blackwell `sm_120a` W4A4 block-scaled Tensor Core prefill + decode and official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) Safetensors directories with block-128 `fp8_block` MoE experts and zero-VRAM FP8 UVA host-mapped PLE tables:

```bash
# Blackwell RTX 5090 / RTX PRO 6000: Native NVFP4 + DFlash2 + lossless BF16 KV (986.8 tok/s Solo 2M, 24.7 GiB VRAM)
hf download Integral-Inference/Qwen4-35B-A3B-NVFP4 --local-dir ./Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B/DFlash2
seppia serve ./Qwen4-35B-A3B-NVFP4 \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant dense=int8,kv=bf16 --ctx 140000 --thinking-answer-reserve 512 --port 8003

# Official FP8 + Native MTP (zero extra download, 1,073.7 tok/s code on RTX PRO 6000)
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./Qwen4-35B-A3B-FP8
seppia serve ./Qwen4-35B-A3B-FP8 \
  --drafter mtp --quant dense=fp8,kv=fp8 --port 8003
```

### 3. Quantized GGUF on 24 GiB GPUs (RTX 3090 / RTX 4090)

Pull `UD-IQ4_XS` (or higher-precision `UD-Q4_K_XL`) from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and the optional 754 MB drafter from [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2):

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./Qwen4-35B-A3B/UD-IQ4_XS
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B/DFlash2

# Recommended 24 GiB serving: DFlash2 + FP8 KV + thinking guardrails
seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=fp8 --embed-host --thinking-answer-reserve 512 --thinking-loop-guard on --port 8003

# Native MTP (zero extra download)
seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter mtp --quant kv=fp8 --embed-host --port 8003

# Ultra-compact KV (SealKV 2-bit) for maximum context headroom on 24 GiB GPUs
seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --port 8003
```

Open `http://127.0.0.1:8003` for the built-in chat UI, point OpenAI clients at `http://127.0.0.1:8003/v1` (`/v1/chat/completions`, `/v1/responses`), or point Claude Code / Anthropic SDKs at `http://127.0.0.1:8003` (`/v1/messages`).

### 4. Run Inkling-2-Mini

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini

# Hybrid DSpark + SealKV 2-bit (22.4 GiB VRAM)
seppia serve ./Inkling-2-Mini \
  --drafter hybrid --quant kv=seal2,dense=int8,vision=int8 --port 8003

# Plain decode with k8v4 KV
seppia serve ./Inkling-2-Mini \
  --drafter none --quant kv=k8v4,dense=int8 --port 8003
```

---

## Memory and KV Precision

### 0.00 GiB VRAM N-Gram Table (PLE)

Qwen4-35B-A3B stores a 20.5B-parameter per-layer n-gram embedding table (11 GB in GGUF shard 2, or native FP8 in Official FP8 Safetensors). `seppia` maps that table into host RAM via pinned UVA or read-only hugepage `mmap` with `0.00 GiB` GPU VRAM. Active rows stream over PCIe overlapped behind layer 0 at `0.005 ms` GPU cost. Keep GGUF shards in the same folder and pass shard 1 to `seppia` (or pass `--ple-path /path/to/ple.gguf`).

### KV Cache Formats

Choose KV precision per workload with `--quant kv=<fmt>` — from lossless `bf16` and hardware `fp8` to [TurboQuant](https://arxiv.org/abs/2504.19874) and trellis-coded [SealKV](https://arxiv.org/abs/2612.02036) in zero-spill CUDA kernels. Elastic CUDA VMM `--kv-grow` is on by default, mapping only active context slabs physically at boot. Full scaling curves and Qwen4 / Inkling-2-Mini footprints live in [docs/sealkv.md](docs/sealkv.md).

| Format | Bits / Val | KV VRAM @ 1M | 4K Mean KL ↓ | Top-1 Match ↑ | Spec Violations |
|---|---:|---:|---:|---:|---:|
| `k8v4` | 6.06 | 12.13 GiB | 0.003474 | 94.12% | — |
| `tq4` | 4.06 | 8.13 GiB | 0.002057 | 97.06% | 1 |
| `tq3` | 3.06 | 6.13 GiB | 0.011500 | 97.06% | 2 |
| `seal4` | 4.41 | 8.82 GiB | 0.001062 | 100.00% | 0 |
| `seal3` | 3.41 | 6.82 GiB | 0.002047 | 97.06% | 0 |
| **`seal2`** | **2.41** | **4.82 GiB** | **0.004645** | **97.06%** | **0** |

*Measured on Inkling-2-Mini against unquantized BF16 with `dense=int8`. Lower Mean KL stays closer to BF16 logits; higher Top-1 Match agrees more often on the greedy token; Spec Violations counts speculative verify mismatches against BF16, where `0` is exact.*

---

## Benchmarks

Verified clean-room snapshot for **`seppia v0.7.0` (`9ab6bfe`)** with CUDA Graphs on, `0` register spills across hot and cold kernels on CUDA `12.8` and `13.4` (`10,186` `sm_120`/`sm_120f` entries checked), `0.00 MiB` VRAM leak (`profile_mem.py --repeat 2`), and `vision=off`. Single-GPU throughput tables use [`Francesco/llm-serving-bench`](https://huggingface.co/datasets/Francesco/llm-serving-bench) `v3.3` at `temperature=0.0`; all throughput numbers are **tok/s** unless a unit is shown.

### Official `truetok.dev` Deep `2M` Evaluation — RTX 5090 & RTX 3090

Full-suite sealed `truetok.dev` Deep `2M` evaluations (`720/720` Everyday tasks, `1,355k–1,366k` total tokens, `0` swap, verified via `truetok verify`) on **RTX 5090** (`NVFP4`, `dense=int8,kv=bf16`) and **RTX 3090** (`UD-IQ4_XS`, `kv=int8`, `--embed-host`). `seppia v0.7.0` is **#1** in Solo Decode, Cache TTFT, C=8 Concurrent, Run Time (full-token runs), and Efficiency on RTX 5090, and **#1** in Solo Decode, Cold Prefill, Cache TTFT, and C=8 Concurrent on RTX 3090.

#### RTX 5090 Deep `2M` — `sm_120a`, 32 GiB, `Qwen4-35B-A3B`

| Engine | Quant | KV | Quality | Solo tok/s | HE+ tok/s | Reasoning tok/s | Cold Prefill tok/s | Cache TTFT ms | C=4 tok/s | C=8 tok/s | Run Time | Peak VRAM GiB | tok/s/W |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`seppia` `v0.7.0`** | `NVFP4` | `bf16` | 80.5% | **986.8** | **1,364.3** | **1,127.7** | 29,109 | **29.5** | 600.3 | **687.9** | **32m 38s** | 24.7 | **2.50** |
| `qwen4_fast` `v0.4.2` | `MXFP6-NVFP4` | `fp8` | 80.5% | 912.0 | 1,191.7 | 1,077.4 | 18,878 | 197.1 | 606.7 | FAIL | 34m 01s | 28.2 | 2.32 |
| `Basalt` `v0.7.3` | `NVFP4` | `int8` | 81.9% | 834.6 | 1,055.6 | 962.2 | **30,552** | 44.7 | **1,062.2** | FAIL | 37m 51s | 28.8 | 2.13 |
| `qwengine` `v2026.12` | `NVFP4` | `k8v8` | 78.8% | 844.1 | 1,020.4 | 974.6 | 24,804 | 232.0 | 540.6 | FAIL | 40m 04s | **23.8** | 2.12 |
| `QEngine` `v2.3.0` | `KF4-DenseINT8` | `q8_0` | **83.3%** | 584.5 | 810.4 | 661.3 | 17,915 | 490.0 | 911.0 | FAIL | 49m 37s | 25.8 | 1.70 |
| `Strata` `v0.2.30` | `Balanced-v3` | `int8` | 82.5% | 289.3 | 328.9 | 316.2 | 1,508 | 12,800.0 | 239.4 | FAIL | 93m 02s | 30.4 | 0.72 |

#### RTX 3090 Deep `2M` — `sm_86`, 24 GiB, `Qwen4-35B-A3B`

| Engine | Quant | KV | Quality | Solo tok/s | HE+ tok/s | Reasoning tok/s | Cold Prefill tok/s | Cache TTFT ms | C=4 tok/s | C=8 tok/s | Run Time | Peak VRAM GiB | tok/s/W |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`seppia` `v0.7.0`** | `UD-IQ4_XS` | `int8` | 82.4% | **537.5** | **740.8** | **618.8** | **9,030** | **45.5** | 344.3 | **350.2** | **59m 12s** | 21.3 | 1.59 |
| `qwen4_fast` `v0.4.2` | `UD-IQ4_XS` | `int8` | 82.5% | 510.2 | 709.7 | 569.9 | 4,895 | 238.5 | 306.9 | FAIL | 64m 19s | 21.7 | **1.60** |
| `QEngine` `v2.3.0` | `KF4-DenseINT8` | `int8` | **83.2%** | 358.0 | 485.7 | 355.4 | 8,534 | 315.9 | 598.5 | FAIL | 76m 01s | 23.4 | 1.04 |
| `HyperQwen` `v2026.12` | `INT4-Marlin` | `fp8-host` | 79.6% | 397.6 | 479.2 | 437.4 | 6,212 | 13,311.8 | **623.5** | FAIL | 76m 19s | 23.0 | 1.15 |
| `tqLLM` `v3.2.0` | `UD-IQ4_XS` | `q8_0` | 80.9% | 326.4 | 501.2 | 349.7 | 4,323 | 123.6 | 290.9 | FAIL | 52m 18s | 23.2 | 1.00 |
| `ExLlamaV3` `v1.7.4` | `EXL3-3.65bpw` | `q8` | 79.5% | 235.3 | 272.3 | 257.0 | 4,361 | 231.6 | 268.6 | FAIL | 125m 25s | **20.0** | 0.68 |
| `Strata` `v0.2.30` | `Balanced-v3` | `int8` | 81.8% | 130.7 | 150.5 | 145.9 | 731 | 108,424.3 | 116.8 | FAIL | 212m 02s | 23.3 | 0.40 |

*Note: `tqLLM` completed `1,137k` tokens on 3090 2M vs `1,355k` for `seppia` and `qwen4_fast`. All `seppia` runs use full `1,355k–1,366k` tokens and `0.0 MiB` swap.*

### Qwen4-35B-A3B on RTX PRO 6000 Blackwell

Measured on one **RTX PRO 6000 Blackwell** (`sm_120`, `96 GiB`) in **`v0.7.0` (`9ab6bfe`)** comparing ModelOpt `NVFP4`, Official Hugging Face `Qwen/Qwen4-35B-A3B-FP8`, and Unsloth GGUF `UD-IQ4_XS` (`DFlash2` drafter):

#### Decode Throughput — RTX PRO 6000 Blackwell

| Checkpoint | Dense | KV | `DFlash2` MT-Bench tok/s | `DFlash2` Math tok/s | `DFlash2` Code tok/s | Code TTFT ms |
|---|---|---|---:|---:|---:|---:|
| **`NVFP4`** | `int8` | `bf16` | **601.8** | 1,078.9 | **1,382.4** | **18.4** |
| **`NVFP4`** | `int8` | `seal2` | 559.9 | **1,089.1** | 1,352.8 | **18.4** |
| Official `FP8` | `int8` | `seal2` | 468.3 | 818.7 | 1,154.7 | 23.9 |
| `UD-IQ4_XS` | native | `int8` | 561.5 | 1,028.6 | 1,101.8 | 21.8 |

#### Cold Prefill and 224K Long-Context — RTX PRO 6000 Blackwell

| Checkpoint | Dense | KV | 16K Prefill tok/s | 32K Prefill tok/s | 224K Prefill tok/s | 224K Decode tok/s | 224K Peak VRAM GiB |
|---|---|---|---:|---:|---:|---:|---:|
| Official FP8 | `fp8` | `fp8` | **33,320.8** | **33,161.6** | **30,389.4** | 282.0 | 36.77 |
| Official FP8 | `bf16` | `fp8` | 29,789.0 | — | 27,574.9 | — | — |
| `UD-Q4_K_XL` | native | `fp8` | 30,520.7 | — | 27,083.1 | — | — |
| `UD-IQ4_XS` | native | `fp8` | 31,880.7 | — | 28,897.2 | **308.8** | **22.20** |

### Qwen4-35B-A3B on 24 GiB GPUs — RTX 4090 and RTX 3090

Measured in **`v0.7.0` (`9ab6bfe`)** with `kv=int8` and `--embed-host` (`350 W` on RTX 3090). On RTX 4090, `UD-IQ4_XS` hits **`1,031.9 tok/s`** HumanEval code (`831.6 tok/s` math, `557.1 tok/s` across 35 short+code prompts, `25.0 ms` median TTFT, `19.92 GiB` VRAM), **`21,305 tok/s`** 16K prefill, and **`17,760 tok/s`** 224K prefill.

#### RTX 4090 — `sm_89`, 24 GiB

| Checkpoint | KV | `DFlash2` Short+Code tok/s | `DFlash2` Math tok/s | `DFlash2` Code tok/s | 16K Prefill tok/s | 224K Prefill tok/s | 224K Decode tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `UD-IQ4_XS` | `int8` | **557.1** | **831.6** | **1,031.9** | **21,305** | **17,760** | **233.2** |
| `UD-Q4_K_XL` | `fp8` | 496.3 | — | 731.6 | — | — | — |

#### RTX 3090 — `sm_86`, 350 W, 24 GiB, `--embed-host`

| Checkpoint | KV | Plain Short tok/s | `DFlash2` Short tok/s | `DFlash2` Code tok/s |
|---|---|---:|---:|---:|
| `UD-IQ4_XS` | `fp8` | **211.7** | **391.5** | **698.4** |
| `UD-Q4_K_XL` | `fp8` | 190.1 | 355.7 | 608.7 |

#### 12 GiB and 16 GiB Low-VRAM Support

<p align="center">
  <img src="docs/assets/fig_vram_lru_scaling.png" alt="seppia GPU Per-Expert LRU Cache scaling across 12 GiB, 16 GiB, and 24 GiB VRAM" width="100%">
</p>

`seppia` runs `Qwen4-35B-A3B UD-IQ4_XS` with 128K context on 12 GiB and 16 GiB GPUs using an on-device per-expert GPU LRU slot cache ([`src/kernels/moe/cache.cu`](src/kernels/moe/cache.cu)) inside the captured CUDA graph, with zero overhead on 24 GiB cards and bit-exact logits. Measured on RTX 3090 under real VRAM caps via [`tools/vram_balloon.cu`](tools/vram_balloon.cu) at `ctx=131K`, `kv=seal2`:

| VRAM Budget | Cached Slots | Hit Rate | Peak VRAM | Plain tok/s | Native MTP tok/s | `DFlash2` tok/s |
|---|---:|---:|---:|---:|---:|---:|
| **16 GiB** | 183–192 / 256 | 95.3%–97.6% | 15.2 GiB | 149.0 | — | **470.9** |
| **12 GiB** | 120–129 / 256 | 83.4%–90.5% | 11.2 GiB | 125.3 | **162.1** | **280.9** |

```bash
# Auto-fits 12 GiB or 16 GiB GPUs with 128K context
seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --vram-budget auto --ctx 131072 --port 8003
```

### Inkling-2-Mini — `NVFP4 + MXFP8`, `kv=seal2`, `dense=int8`, `ctx=262K`

Measured in-process via `seppia bench` (`v0.7.0` RTX 4090 refresh: Plain **`207.9 tok/s`**, Spec **`337.3 tok/s`**).

| GPU | Mode | All Short tok/s | MT-Bench tok/s | Code tok/s | Math tok/s | 4K Prefill tok/s | 4K Decode tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | Plain | 283.6 | 287.6 | 288.5 | 291.4 | 19,906 | 270.8 |
| RTX PRO 6000 | `DSpark` | 402.4 | 354.3 | 448.1 | 479.2 | — | — |
| RTX PRO 6000 | `DFlash2` | **472.6** | **410.2** | **496.6** | **597.9** | — | — |
| RTX 4090 | Plain | **207.9** | 208.9 | 207.8 | 209.1 | 14,202 | 199.4 |
| RTX 4090 | `DSpark` | 290.3 | 260.9 | 319.4 | 338.2 | — | — |
| RTX 4090 | `DFlash2` | **337.3** | **300.3** | **368.8** | **436.5** | — | — |
| RTX 3090 | Plain | 156.2 | 161.1 | 158.3 | 158.2 | 6,460 | 151.0 |
| RTX 3090 | `DSpark` | 223.3 | 206.4 | 245.9 | 261.9 | — | — |
| RTX 3090 | `DFlash2` | **246.0** | **220.9** | **265.2** | **314.7** | — | — |

`kv=seal2` runs at 98.2%–98.3% of `kv=k8v4` decode speed across all three GPUs while saving 3.3–3.6 GiB VRAM at 512K context; see [docs/sealkv.md](docs/sealkv.md).

---

## Serving Features

### Thinking Guardrails (`--thinking-answer-reserve`, `--thinking-loop-guard`, and close notes)

When serving reasoning models over OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), built-in guardrails eliminate empty answers and degenerate reasoning loops without altering normal completions:

- **`--thinking-answer-reserve N`:** Reserves at least `min(N, max(min(64, max_new_tokens/2), max_new_tokens/3))` output tokens for the final answer when thinking is active and no explicit request thinking budget is passed (recommended `--thinking-answer-reserve 512`).
- **`--thinking-loop-guard [off|on|N]`:** Enabled by default (`32`-token repeated trailing `N`-gram detector, range `[8, 128]`) inside the last 2048 thinking tokens; cleanly closes `</think>` so generation finishes with an answer.
- **`--thinking-close-note TEXT` / `--thinking-loop-note TEXT`:** Model-agnostic transition sentence tokenized via the loaded model's tokenizer and emitted before `</think>` when the budget or loop guard fires (pass `""` to emit raw `</think>` only).

```bash
seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=fp8 --embed-host \
  --thinking-answer-reserve 512 --thinking-loop-guard on --port 8003
```

### Structured Outputs (`response_format`: `json_object` and `json_schema`)

`seppia serve` enforces OpenAI `response_format` (`json_object` and `json_schema`, including `enum`, `minItems`, `maxItems`, `additionalProperties`, `$ref`, `anyOf`, and `pattern`) **by default** via vendored [XGrammar](https://github.com/mlc-ai/xgrammar) and a zero-spill GPU logit bitmask kernel. Reasoning inside `<think>...</think>` stays unconstrained, grammar enforcement activates right after `</think>` (or immediately when thinking is disabled), and `DFlash2` / `Hybrid DSpark` speculative verification stays active (`553.9 tok/s` constrained vs `565.5 tok/s` unconstrained on RTX 4090). Pass `--structured-outputs off` (or `--no-structured-outputs`) to disable enforcement and fail loudly with HTTP `400`.

```bash
curl -s http://127.0.0.1:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "temperature": 0.7,
    "messages": [{"role": "user", "content": "Classify this scene: astronaut on the moon."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "facets",
        "strict": true,
        "schema": {
          "type": "object",
          "additionalProperties": false,
          "required": ["occasion"],
          "properties": {
            "occasion": {
              "type": "array",
              "minItems": 1,
              "maxItems": 3,
              "items": {"type": "string", "enum": ["party", "festival", "wedding", "birthday"]}
            }
          }
        }
      }
    }
  }'
```

### API Key Authentication (`--api-key`)

`seppia serve` is unauthenticated by default, which is fine on `127.0.0.1` but publishes an open inference server the moment `--host` is anything else. Pass `--api-key` to require a key on every `/v1/*` route:

```bash
# key on the command line
seppia serve MODEL --host 0.0.0.0 --api-key "s3cret"

# or from a file, so it stays out of the process list and shell history
seppia serve MODEL --host 0.0.0.0 --api-key-file /etc/seppia/api.key

# or from the environment, when neither flag is passed
SEPPIA_API_KEY=s3cret seppia serve MODEL --host 0.0.0.0
```

Both header forms are accepted, so OpenAI- and Anthropic-style clients work unchanged:

```bash
curl -s http://127.0.0.1:8003/v1/models -H "Authorization: Bearer s3cret"
curl -s http://127.0.0.1:8003/v1/models -H "x-api-key: s3cret"
```

- A missing or wrong key returns HTTP `401` with a JSON error body and a `WWW-Authenticate: Bearer` header, so clients report "unauthorized" rather than a transport failure.
- The key is compared without an early exit on the first differing byte, and is never written to the log.
- `/` (the chat UI) and `/health` stay reachable without a key: the former is static HTML that cannot send a header before it loads, the latter is what orchestrators poll and carries no model data. The bundled chat UI keeps the key in `localStorage`; when the server refuses a turn, the error under it links to the field.
- `--api-key` and `--api-key-file` are mutually exclusive, and an empty or whitespace-only key is rejected rather than silently disabling authentication, so `--api-key "$UNSET_VAR"` fails closed instead of publishing an open server.
- With neither flag passed, `SEPPIA_API_KEY` is used if set; with nothing set at all the previous behaviour is kept exactly, so existing localhost setups are unaffected.
- Binding a non-loopback address without a key logs a warning at startup.

### Agent CLI and Diagnostics: `doctor`, `warmup`, and `suffix-build`

```bash
# Inspect GPU capabilities, build metadata, sidecars (DFlash2 / vision / PLE), KV caches, and local agent histories
seppia doctor ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# Machine-readable JSON diagnostics (CI, remote provisioning, support tickets)
seppia doctor --json

# Pre-warm and park the default OpenCode system+tools prefix on NVMe (0.97 s prefill -> 0.40 s Turn-1 TTFT)
seppia warmup ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --preset opencode --kv-disk auto

# Build a scrubbed Tier-2 suffix drafting corpus from local OpenCode or Claude Code history
seppia suffix-build ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --from opencode --from claude --since 90d -o ~/.cache/seppia/agent.suffix.bin --stats
```

---

## Build

```bash
cmake --preset dev && cmake --build --preset dev -j    # multi-arch sm_86 + sm_89 + sm_120 -> ./build/dev/seppia
cmake --workflow --preset cpu-tests                    # CPU unit tests, no GPU needed
```

Every `sm_86`, `sm_89`, and `sm_120`/`sm_120a` hot kernel is verified at zero register spills (`STACK:0 LOCAL:0`) via `cuobjdump`.

CLI subcommands: `seppia serve`, `seppia bench`, `seppia ppl`, `seppia validate`, `seppia warmup`, `seppia suffix-build`, and `seppia doctor` (`--json`). See the complete [CLI & Environment Variable Reference](docs/CLI.md) (or run `seppia <cmd> --help-all`) for all flags, presets, and `SEPPIA_*` variables.

Docs: [CLI Reference](docs/CLI.md) · [Architecture Design](DESIGN.md) · [Module Map](docs/MODULES.md) · [Batched Decode Spec](docs/specs/batched_decode.md) · [SealKV Benchmarks](docs/sealkv.md) · [Roofline Ceilings](docs/ceilings.md) · [Perf Engineering](docs/PERF_ENGINEERING.md) · [Coding Style](docs/CODING_STYLE.md)

---

## References & Credits

### Models & Checkpoints

| Work | Link | Role in `seppia` |
|---|---|---|
| Qwen4-35B-A3B | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Target hybrid MoE + PLE + QSA architecture and Official FP8 checkpoint |
| Unsloth GGUF | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | Quantized `UD-IQ4_XS` / `UD-Q4_K_XL` weights and host-mapped PLE shard |
| RadixArk DFlash2 | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Pretrained block-diffusion speculative drafter for Qwen4 |
| Inkling-2-Mini | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Target looped MoE + multimodal ViT architecture |
| Inkling-2-Mini DFlash2 | [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | Block-diffusion drafter and published 1x H200 SGLang reference |
| Qwen4 Uncensored Quants | [dealignai GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) · [NVFP4](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) | Community calibrated uncensored Qwen4-35B-A3B checkpoints |
| tela | [sfumato-ai/tela](https://github.com/sfumato-ai/tela) | Sibling bare-metal C++20/CUDA engine for MiniMax-H3 |

### Attention & KV Compression

| Work | Link | Role in `seppia` |
|---|---|---|
| SealKV | [arXiv:2612.02036](https://arxiv.org/abs/2612.02036) | CPTC `L=10` trellis-coded 2–4 bit KV compression |
| TurboQuant | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) | Hadamard-rotated 3-bit and 4-bit KV cache formats |
| FlashAttention-2 | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Online-softmax tiled attention for prefill and verification |
| FlashAttention-3 | [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | Asynchronous warp-specialized FP8/Hopper+ attention design |
| FlashDecoding | [Stanford CRFM](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) | Split-K long-context decode parallelization across SMs |
| Gated DeltaNet | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) | Linear-attention recurrence design in hybrid attention layers |
| Hyper-Connections | [arXiv:2409.19606](https://arxiv.org/abs/2409.19606) | Multi-stream residual routing in modern transformer blocks |
| Native Sparse Attention | [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) | Hardware-aligned block-sparse long-context attention design |

### Speculative Decoding

| Work | Link | Role in `seppia` |
|---|---|---|
| DFlash & DFlash2 | [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) · [z-lab/dflash](https://github.com/z-lab/dflash) | Parallel block-diffusion speculative drafter |
| DSpark | [arXiv:2607.05147](https://arxiv.org/abs/2607.05147) | Native lightweight drafter for Inkling-2-Mini |
| SuffixDecoding | [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) | Model-free suffix-tree drafting and hybrid speculation |
| Speculative Decoding | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) | Exact rejection-sampling verification (Leviathan et al.) |
| EAGLE-3 | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) | Multi-layer feature fusion for speculative draft heads |
| SpecForge | [sgl-project/SpecForge](https://github.com/sgl-project/SpecForge) · [PR #983](https://github.com/sgl-project/SpecForge/pull/983) | Open drafter training ecosystem and Qwen4 DFlash2 `next_attn_mix` tap spec |
| Multi-Token Prediction | [arXiv:2404.19737](https://arxiv.org/abs/2404.19737) | Multi-token prediction foundation behind Qwen4 native `blk.40` MTP |

### MoE, Quantization & GPU Systems

| Work | Link | Role in `seppia` |
|---|---|---|
| SGLang | [sgl-project/sglang](https://github.com/sgl-project/sglang) · [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | Serving baseline and RadixAttention prefix-caching reference |
| llama.cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF v3 container spec, K/IQ quantization layouts, Jinja runtime |
| ik_llama.cpp | [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | Low-bit GGUF quantization formats and consumer-GPU MoE ideas |
| Strata | [Niko1221/Strata](https://github.com/Niko1221/Strata) · [PR #7774](https://github.com/Niko1221/Strata/pull/7774) | Consumer-GPU Qwen4 kernel optimizations and host-RAM streaming inspiration |
| NVIDIA HyperFlare | [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) | Adaptive speculation width (`PrefixEstimate`), Tensor-Core QSA/GDN prefill, and Blackwell kernel patterns |
| DeepSeek-V3 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Fine-grained MoE routing and native MTP architecture reference |
| GPTQ | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | 4-bit weight quantization format supported natively in `seppia` |
| CUTLASS | [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | Tensor Core MMA layouts, swizzling, and warp-specialized patterns |
| FlashInfer | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) · [arXiv:2501.01005](https://arxiv.org/abs/2501.01005) | Split-K attention scheduling and writethrough merge patterns |
| Marlin | [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) · [arXiv:2408.11743](https://arxiv.org/abs/2408.11743) | Register-level INT4/FP4 weight unpacking into Tensor Core fragments |
| Stream-K | [arXiv:2301.03598](https://arxiv.org/abs/2301.03598) | Work-centric persistent GEMM scheduling across SMs |
| OCP Microscaling (MX) | [OCP MX v1.0 Spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | Block-scaled MXFP8 and FP4 tensor formats |
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm) · [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | Paged KV management and serving systems reference |

### Benchmarks & Libraries

| Work | Link | Role in `seppia` |
|---|---|---|
| truetok.dev | [truetok.dev](https://truetok.dev) | Standardized end-to-end quality, SWE, RULER, BFCL v3, and concurrency benchmark |
| llm-serving-bench | [Francesco/llm-serving-bench](https://huggingface.co/datasets/Francesco/llm-serving-bench) | Reproducible `v3.3` multi-domain throughput benchmark suite |
| HumanEval | [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) | Code generation prompts in the `code` suite |
| MATH & MATH-500 | [arXiv:2103.03874](https://arxiv.org/abs/2103.03874) · [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | Math reasoning benchmark suite |
| MT-Bench | [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) | Multi-turn chat prompts in the `mt_bench` suite |
| Vendored C/C++ | [stb_image](https://github.com/nothings/stb) · [cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · [spdlog](https://github.com/gabime/spdlog) · [utf8proc](https://github.com/JuliaStrings/utf8proc) · [libwebp](https://github.com/webmproject/libwebp) · [XGrammar](https://github.com/mlc-ai/xgrammar) | Zero-external-dependency HTTP, JSON, logging, UTF-8, image decoding, and structured outputs |

---

## License

`seppia` is licensed by **ScrapeGraphAI Inc. (Sfumato AI)** under the **[Business Source License 1.1](LICENSE)** (`BUSL-1.1`), converting automatically to **Apache-2.0** four years after each version's release date.

- **Free for personal, academic, non-production, and small-business use:** Individuals, accredited academic/non-profit researchers, non-production evaluation/benchmarking (for any organization), and solo operators or companies with **Total Finances < USD $1,000,000** (consolidated TTM/FY gross revenue, cumulative external funding, or annual operating budget) may use `seppia` in production free of charge — including embedded inside their own applications — with a **60-day grace period** if they grow past $1M.
- **Commercial License required for:** Organizations with **Total Finances >= USD $1,000,000** using `seppia` in production, white-label/managed hosting on behalf of `>= $1M` entities, or standalone general-purpose hosted inference APIs competing with Sfumato AI.
- **Third-party notices & weights:** Vendored library licenses are documented in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). Pretrained model weights (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `DFlash2`, community quants, etc.) are not covered by `seppia`'s license and remain subject to their respective upstream licenses.
- **Contributing:** All external pull requests require signing the [Sfumato AI CLA](CLA.md) (see [CONTRIBUTING.md](CONTRIBUTING.md)).

### Commercial Licensing & Enterprise

Running open LLMs or MoE models in production and need a commercial license, custom model/quantization kernels, or direct engineering support?

- **Email:** [enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com)
- **Book a licensing call:** [calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license)

Built by Sfumato AI at [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia).
