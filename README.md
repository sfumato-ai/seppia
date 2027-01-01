<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="sfumato seppia: bare-metal C++20 and CUDA LLM inference engine" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
One of the fastest LLM inference engines in the world — bare-metal C++20 &amp; CUDA, zero runtime dependencies.
</h3>

<p align="center">
| <a href="#supported-models"><b>Models</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#serve"><b>Serve</b></a> | <a href="#chat-ui"><b>Chat UI</b></a> | <a href="#kv-cache"><b>KV Cache</b></a> | <a href="#batching"><b>Batching</b></a> | <a href="#quickstart"><b>Quickstart</b></a> | <a href="#build"><b>Build</b></a> | <a href="docs/CLI.md"><b>CLI</b></a> | <a href="#license"><b>License</b></a> |
</p>

<p align="center">
  <b>Anthropic banned us for building this, so we use Gemini Neon.</b><br><br>
  <img alt="Anthropic account ban email" src="docs/assets/anthropic-ban.jpeg" width="300">
</p>

[🚨 WHY SEPPIA EXISTS 🚨](https://github.com/sfumato-ai/seppia/issues/509)

`seppia` is a single-binary C++20/CUDA LLM inference engine — no Python, no PyTorch, no external runtime stack, verified at `0` register spills and `0.00 MiB` VRAM leak. Sibling project: [sfumato-ai/tela](https://github.com/sfumato-ai/tela).

- **Supported GPUs:** NVIDIA RTX 30 / 40 / 50 series (`sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` / `sm_120a` Blackwell, RTX PRO 6000, and `sm_121` DGX Spark). Release installers ship `sm_86`/`sm_89`/`sm_120` fatbins — build from source with `--preset sm121` for DGX Spark (or `-DCMAKE_CUDA_ARCHITECTURES=80` for A100). `sm_75` (Turing / RTX 20 / T4) is not supported.

> We are shipping like crazy, we will introduce bugs, regression and fix them on the clock - we are in beta, till we hit v1.0.0 do not consider it stable but workable - love you guys 💝

> [!IMPORTANT]
> **Commercial & Enterprise Licensing (`BUSL-1.1`):** Free for personal, academic, evaluation, and commercial use under **$1M** revenue/funding. Running at **>= $1M** or offering a **hosted API**? **[Book a 15-min call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license)** · **[enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com)** · [ENTERPRISE.md](ENTERPRISE.md)

<p align="center">
  <img alt="seppia streaming Qwen4-35B-A3B UD-IQ4_XS at 804.2 tok/s in 1x real-time on one RTX 4090" src="docs/assets/seppia-demo-qwen4-1m-804tps-41ms.gif" width="100%">
  <br><sub>1x real-time on one 24 GiB RTX 4090: Qwen4-35B-A3B UD-IQ4_XS + DFlash2 + W4A8 Vision in 20.6 GiB VRAM — 804.2 tok/s, 41 ms TTFT (<a href="docs/assets/seppia-demo-qwen4-1m-804tps-41ms.mp4">MP4</a>).</sub>
</p>

---

## Supported Models
- [Qwen4-35B-A3B](#qwen4-35b-a3b)
- [Qwen3.6-35B-A3B](#qwen36-35b-a3b)
- [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b)
- [Muse-Glimmer-1.5-30B](#muse-glimmer-15-30b)
- [Inkling-2-Mini](#inkling-2-mini)

## Benchmarks
All tables use SHA-256-sealed [`truetok`](https://github.com/chenwainuo/truetok) `eval --tier core` receipts against `seppia serve`. `Quality` is the 5-suite mean pass rate, `Solo tok/s` is the 4-suite streaming decode mean, `Prefill tok/s` and `Cache TTFT` are RULER long-context metrics, and `C=4` / `C=8` are multi-thread aggregate throughput. `seppia bench` is our separate built-in offline throughput harness without HTTP; use `truetok` for end-to-end serving comparisons.

## Qwen4-35B-A3B
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): 35B MoE hybrid Gated DeltaNet + full-attention VLM with host-streamed PLE; supports NVFP4, FP8, GGUF, Safetensors, EXL3, Vision, MTP, and Hybrid DFlash2+Suffix.

**Recommended quants:** 3090/4090 [`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with `kv=int8` · 5090/PRO 6000 [`NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) or [`FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) with `dense=fp8,kv=fp8` · Drafter [`DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

```bash
# Speed
seppia serve nvidia/Qwen4-35B-A3B-NVFP4 --drafter hybrid --drafter-path ./Qwen4-35B-A3B-DFlash2 --quant dense=fp8,kv=fp8 --ctx 140000
# Quality
seppia serve Qwen/Qwen4-35B-A3B-FP8 --drafter hybrid --drafter-path ./Qwen4-35B-A3B-DFlash2 --quant kv=fp8 --ctx 140000
# GPU poor 😭
seppia serve ./Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --vram-budget 12gb --quant kv=seal2 --embed-host --ctx auto
```
### Benchmark
| GPU | Quant | Quality | Solo tok/s | Prefill tok/s | Cache TTFT | C=4 tok/s | C=8 tok/s | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | [`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 81.1% | 529.0 | 8,760 | 37.2 ms | 662.4 | 718.0 | 23.0 GiB |
| RTX 4090 | [`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 81.1% | 707.7 | 18,410 | 26.3 ms | 872.7 | 1,195.6 | 23.0 GiB |
| RTX 5090 | [`NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) | 81.9% | 847.9 | 35,387 | 29.3 ms | 1,055.9 | 1,566.0 | 28.5 GiB |
| RTX PRO 6000 | [`NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) | 81.0% | 761.4 | 36,126 | 38.6 ms | 1,037.8 | 1,329.8 | 28.6 GiB |

## Qwen3.6-35B-A3B
[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B): 35B MoE hybrid Gated DeltaNet + full-attention VLM; supports NVFP4, FP8, GGUF, Safetensors, Vision, and Hybrid DFlash2+Suffix.

**Recommended quants:** 3090/4090 [`NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) or [`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · 5090/PRO 6000 [`NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) or [`FP8`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) with `kv=fp8` · Drafter [`DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2).

```bash
# Speed
seppia serve nvidia/Qwen3.6-35B-A3B-NVFP4 --drafter hybrid --drafter-path ./Qwen3.6-35B-A3B-DFlash2 --quant dense=fp8,kv=fp8 --ctx 140000
# Quality
seppia serve Qwen/Qwen3.6-35B-A3B-FP8 --drafter hybrid --drafter-path ./Qwen3.6-35B-A3B-DFlash2 --quant kv=fp8 --ctx 140000
# GPU poor 😭
seppia serve ./Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --vram-budget 12gb --quant kv=seal2 --ctx auto
```
### Benchmark
| GPU | Quant | Quality | Solo tok/s | Prefill tok/s | Cache TTFT | C=4 tok/s | C=8 tok/s | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | [`NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) | 71.4% | 864.0 | 15,738 | 434.4 ms | 1,241.6 | 1,886.5 | 29.6 GiB |
| RTX PRO 6000 | [`NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) | 67.3% | 848.1 | 18,185 | 433.8 ms | 1,312.0 | 1,709.2 | 30.3 GiB |

## NemoChonk-Nano-95B-A7B
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview): Mistral 5 95B MoE VLM; supports MXFP4, GGUF, Vision, Native MTP, and hybrid CPU+GPU spilled MoE.

**Recommended quants:** 3090/4090 [`UD-Q4_K_XL`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) with `kv=int8` and hybrid spill · 5090 [`MXFP4`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) with `dense=mxfp8` and hybrid spill · PRO 6000 [`MXFP4`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) resident with MTP.

```bash
# Speed
seppia serve mistralai/NemoChonk-Nano-95B-A7B-Preview --quant dense=mxfp8,kv=int8 --drafter mtp --ctx 140000
# Quality
seppia serve mistralai/NemoChonk-Nano-95B-A7B-Preview --quant dense=bf16,kv=bf16 --drafter mtp --ctx 140000
# GPU poor 😭
seppia serve ./NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --quant kv=int8 --spill-mode hybrid --ctx 32768
```
### Benchmark
| GPU | Quant | Quality | Solo tok/s | Prefill tok/s | Cache TTFT | C=4 tok/s | C=8 tok/s | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 81.0% | 96.0 | 1,360 | 150.9 ms | 80.8 | 53.3 | 23.2 GiB |
| RTX 5090 | [`MXFP4`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 77.7% | 169.1 | 7,578 | 8,091.2 ms | 100.5 | 101.2 | 31.4 GiB |
| RTX PRO 6000 | [`MXFP4`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 83.6% | 240.2 | 16,386 | 66.0 ms | 410.6 | 563.5 | 57.2 GiB |

## Muse-Glimmer-1.5-30B
[meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): Meta 30B dense multimodal transformer with 3:1 sliding-window and full attention up to 1M context; supports NVFP4, FP8, GGUF, Unsloth `UD-Q4_K_XL`, `mmproj` Vision, and Tree-DFlash2+Suffix.

**Recommended quants:** 3090 [`Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) or [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) with `kv=int8` · 4090/5090/PRO 6000 [`NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) with `kv=fp8` · Drafter [`NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant).

```bash
# Speed
seppia serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 --drafter hybrid --drafter-path ./Muse-Glimmer-1.5-30B-NVFP4-assistant --quant kv=fp8 --ctx 140000
# Quality
seppia serve meta-models/Muse-Glimmer-1.5-30B --quant kv=bf16 --ctx 140000
# GPU poor 😭
seppia serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --quant kv=seal2 --ctx auto
```
### Benchmark
| GPU | Quant | Quality | Solo tok/s | Prefill tok/s | Cache TTFT | C=4 tok/s | C=8 tok/s | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | [`NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | 64.2% | 317.4 | 10,392 | 213.9 ms | 344.3 | 475.3 | 27.0 GiB |

## Inkling-2-Mini
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): looped sliding-window + full-attention MoE supporting all 7 KV formats including 2-bit SealKV; supports NVFP4, MXFP8, EXL3, GGUF, DSpark, and DFlash2.

**Recommended quants:** 3090/4090 [`NVFP4`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) or [`UD-IQ4_XS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) with `kv=seal4` or `seal2` · 5090/PRO 6000 [`NVFP4`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with `dense=int8,kv=seal2` · Drafter [`DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2).

```bash
# Speed
seppia serve thinkingmachines/Inkling-2-Mini --drafter hybrid --drafter-path ./Inkling-2-Mini-DFlash2 --quant dense=int8,kv=seal2 --ctx 262144
# Quality
seppia serve thinkingmachines/Inkling-2-Mini --drafter hybrid --drafter-path ./Inkling-2-Mini-DFlash2 --quant kv=seal4 --ctx 262144
# GPU poor 😭
seppia serve ./Inkling-2-Mini-UD-IQ4_XS.gguf --vram-budget 12gb --quant kv=seal2 --ctx auto
```
### Benchmark
| GPU | Quant | Quality | Solo tok/s | Prefill tok/s | Cache TTFT | C=4 tok/s | C=8 tok/s | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| — | — | — | — | — | — | — | — | — |

*Pending `truetok --tier core` receipts. Earlier `seppia bench` runs with `NVFP4`, `kv=seal2`, and DFlash2 measured 246.0 tok/s on RTX 3090, 337.3 tok/s on RTX 4090, and 472.6 tok/s on RTX PRO 6000.*

## Serve
Single binary serving OpenAI `/v1/chat/completions` and `/v1/responses`, Anthropic `/v1/messages`, `/metrics`, and `/admin`. Supports API key auth, zero data retention via `--zdr`, vendored XGrammar structured outputs, and thinking guardrails.

```bash
# Authenticated LAN server with zero data retention
seppia serve <model> --host 0.0.0.0 --port 8003 --api-key-file ./api.key --zdr
# Reasoning guardrails and structured outputs
seppia serve <model> --default-effort medium --thinking-max-tokens 2048 --thinking-loop-guard on --structured-outputs on
# Multi-model server from an INI preset
seppia serve --models-preset ./models.ini --port 8003
```

## Chat UI
Built-in offline web app at `http://127.0.0.1:8003` with streaming chat, vision uploads, and live GPU and `tok/s` telemetry. Zero external assets or frontend build steps required.

```bash
# Launch server with built-in web UI at http://127.0.0.1:8003
seppia serve <model> --ctx auto
# Same web UI plus live terminal telemetry HUD
seppia serve <model> --ctx auto --hud
```

<p align="center"><img src="docs/assets/seppia-chat-ui.png" alt="seppia serve built-in Chat UI" width="100%"></p>

## KV Cache
Supports 7 KV formats (`bf16`, `fp8`, `int8`, `seal4`, `seal42`, `seal3`, `seal2`) with elastic CUDA VMM growth and L1/L2/L3 VRAM, pinned RAM, and NVMe prefix tiering. Auto-selection defaults to `fp8` (`sm_89+`) or `int8` (`sm_86`) and never drops below `seal4`; see [SealKV](docs/sealkv.md) for 2–4 bit KV details. Fits oversized MoE checkpoints via `--vram-budget auto` and hybrid expert spill.

### KV Format Quality
| Model | `bf16` | `fp8` | `int8` | `seal4` | `seal42` | `seal3` | `seal2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 97.8% | 94.4% | 96.7% | 97.8% | 94.4% | 94.4% | 94.4% |
| Qwen3.6-35B-A3B | 100.0% | 97.8% | 97.8% | 97.8% | 97.8% | 97.8% | 97.8% |
| NemoChonk-Nano-95B | 97.8% | 97.8% | 97.8% | 97.8% | 97.8% | 97.8% | 97.8% |
| Muse-Glimmer-1.5-30B | 100.0% | 100.0% | 96.7% | 92.2% | 96.7% | 100.0% | 96.7% |
| Inkling-2-Mini | 91.1% | 97.8% | 97.8% | 97.8% | 95.6% | 95.6% | 97.8% |

*Measured with `truetok` (HumanEval+, BFCL v3, 32K RULER): `fp8` on RTX 4090 (`sm_89`), `bf16`/`int8`/`seal*` on RTX 3090 (`sm_86`).*

```bash
# Elastic CUDA VMM with 2-bit SealKV and L2/L3 RAM + NVMe prefix caching
seppia serve <model> --quant kv=seal2 --kv-grow on --kv-host-budget 8gb --kv-disk auto --kv-disk-budget 32gb
# Full-VRAM auto budget with FP8 KV cache
seppia serve <model> --quant kv=fp8 --vram-budget auto --ctx auto
# Tight 12 GiB VRAM cap with hybrid MoE expert spill and 4-bit SealKV
seppia serve <model> --vram-budget 12gb --spill-mode hybrid --quant kv=seal4 --ctx auto
```

## Batching
Continuous batching up to `--max-batch 64` with multi-slot speculative decoding and chunked prefill paced by `--itl-target-ms`. Isolate prefix caches per caller with `--cache-isolation tenant` or disable cross-request sharing with `off`.

```bash
# High-throughput multi-slot speculative batching
seppia serve <model> --max-batch 16 --multi-slot-spec on --itl-target-ms 50
# Multi-tenant isolation with automatic batch sizing
seppia serve <model> --max-batch auto --cache-isolation tenant
```

## Quickstart
```bash
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/seppia/main/install.sh | sh
seppia serve <model-path-or-hf-repo> --ctx auto
```

### Safe upgrades and offline rollback

Run the installer again to upgrade. It stages a complete release on the destination
filesystem and starts its executable with `--help` before publishing it. The previous
working runtime (including its matching CUDA libraries) remains available. No model,
configuration or cache directory is rolled back. A content fingerprint and startup
check detect damaged managed bundles. Reinstalling identical healthy contents is a
no-op; repairing a broken current release preserves a distinct healthy previous one
when available. Stop long-running servers before
switching, allow room for the download, staged release and retained bundles, and keep
the private install prefix writable only by its owner. Content fingerprints check
local integrity, not publisher authenticity.

- **Linux** (Python 3.6+): the normal `~/.local/bin/seppia` entry points through a
  selector replaced with one rename. Roll back without downloading anything:
  `~/.local/.seppia-releases/rollback`, or `sh ./install.sh --rollback` with a saved
  installer. A subsequent rollback toggles the two releases.
- **Windows x64:** run `& "$env:LOCALAPPDATA\seppia\.seppia-releases\rollback.ps1"`,
  or `.\install.ps1 -Rollback` with a saved installer. On first adoption restart other
  terminals: the installer prepends `.seppia-releases\current\bin` and
  `.seppia-releases\previous\bin` to User PATH. Users who invoke the historical absolute
  `bin\seppia.exe` path should switch to `seppia` on PATH. An existing legacy
  executable and its files are left alone. Use `-NoModifyPath` to opt out of PATH edits.
- With a custom `SEPPIA_INSTALL_DIR`, use that prefix instead of the defaults above.
  On the first managed install, a recognized legacy runtime is copied and checked before
  it becomes the rollback target. A genuinely new install has nothing to roll back to.
  Install/rollback commands serialize their changes. Linux selects the active and previous
  bundles together. Windows moves complete directories: this is **not** one atomic NTFS
  operation. During promotion the fallback PATH entry may serve the previous binary;
  the next successful install or rollback recovers an interrupted switch. A pending
  Windows rollback retains its target; a repeated rollback completes that switch
  instead of immediately toggling back. Locked Windows
  files can prevent a switch; stop the running process and retry. Neither installer
  guarantees durability across power loss. Leftover staging directories following a
  hard kill may consume disk space; do not remove them while an installer is running.

## Build
Requires CMake 3.28+, Ninja, C++20, and CUDA 12.4+; `sm_120a` needs CUDA 12.8+ and L2 hints need 13.4+:
```bash
git clone https://github.com/sfumato-ai/seppia.git && cd seppia
cmake --preset sm89 && cmake --build --preset sm89 -j   # presets: sm86, sm89, sm120, dev
cmake --workflow --preset cpu-tests
```
Docs: [CLI](docs/CLI.md) · [Design](DESIGN.md) · [Modules](docs/MODULES.md) · [SealKV](docs/sealkv.md) · [Perf](docs/PERF_ENGINEERING.md) · [Style](docs/CODING_STYLE.md)

## License
Licensed by **ScrapeGraphAI Inc.** under **[BUSL-1.1](LICENSE)**, converting to Apache-2.0 after 4 years; free under **$1M** revenue/funding. Commercial licenses at `>= $1M` or for hosted APIs: [enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com) · [Book a call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CLA.md](CLA.md).
