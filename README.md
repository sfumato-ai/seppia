<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="seppia: bare-metal C++20 and CUDA inference engine for Inkling-2-Mini" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
Bare-metal C++20 and CUDA inference engine for Inkling-2-Mini
</h3>

<p align="center">
| <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#build"><b>Build</b></a> | <a href="#usage"><b>Usage</b></a> | <a href="#modes-and-caches"><b>Modes &amp; Caches</b></a> | <a href="#quality"><b>Quality</b></a> | <a href="#documentation"><b>Docs</b></a> | <a href="#references"><b>References</b></a> |
</p>

---

`seppia` is a single-binary C++20 and CUDA inference engine for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with zero Python runtime dependencies. It ships native Linux and Windows CUDA 12.8 builds for RTX 3090, RTX 4090, and RTX 5090, and fits up to 1,400,000 context tokens natively on a single 24 GB GPU.

Four commands are built into the binary. `seppia serve` runs an OpenAI-compatible HTTP/SSE server and embedded Sfumato chat UI. `seppia bench` runs throughput sweeps and `llm-serving-bench v3.3`. `seppia validate` verifies full-vocabulary logits, greedy paths, and speculative invariance against BF16. `seppia suffix-build` compiles source files or session logs into a read-only `mmap` Tier-2 suffix corpus for hybrid speculative decoding. Sibling project: [sfumato-ai/tela](https://github.com/sfumato-ai/tela).

<p align="center">
  <img alt="seppia streaming Inkling-2-Mini at 455.5 tok/s in 1x real-time on RTX 4090" src="docs/assets/seppia-demo-455tps.gif" width="100%">
</p>

<p align="center">
  <sub>1x real-time capture on a single RTX 4090: 460 tokens in 1.01 s at 455.5 tok/s, 40 ms TTFT, 4.34 tok/round, 21.5 GiB VRAM, 500K context. <a href="docs/assets/seppia-demo-455tps.mp4">Full 60 FPS MP4</a>.</sub>
</p>

## Benchmarks

<p align="center">
  <img alt="seppia speculative decoding and long-context TurboQuant benchmarks on RTX 4090 and RTX 3090" src="docs/assets/fig_seppia_benchmarks.png" width="100%">
</p>

All measurements ran on idle NVIDIA RTX 4090 and RTX 3090 GPUs serving `Inkling-2-Mini` with `dense=int8` and CUDA Graphs active. Metric key: `tok/s` is decode throughput in tokens per second, higher is better; `TTFT` is time to first token, lower is better; `Tok / Step` is average accepted tokens per verify step, higher is better.

### RTX 4090 vs RTX 3090 Headline Throughput

Measured with `llm-serving-bench v3.3` using `dense=int8` at `ctx=512,000` for 4K to 500K runs and `ctx=1,000,256` for the native 1M run, with identical token budgets across both 24 GB GPUs.

| Workload | Mode | RTX 4090 tok/s | RTX 4090 TTFT / VRAM | RTX 3090 tok/s | RTX 3090 TTFT / VRAM |
|---|---|---:|---:|---:|---:|
| Short + Code, 80 prompts | Stock DSpark, `tq4` | **293.7** | 44.4 ms median | **230.8** | 65.7 ms median |
| HumanEval, 20 prompts | Stock DSpark, `tq4` | **345.2** | 47.6 ms median | **266.7** | 73.5 ms median |
| Agent, 3 sessions, 24 turns | Stock DSpark, `tq4` | **317.7** | 80.6 ms follow-up | **232.7** | 164.0 ms follow-up |
| 500K Long, `tokens=256` | Stock DSpark, `k8v4` | **173.1** | 23,839 MiB | **139.9** | 24,039 MiB |
| 500K Plain, `--drafter none` | `k8v4` | 87.3 | 23,587 MiB | 71.5 | 23,545 MiB |
| 500K Plain, `--drafter none` | `tq4` | 107.6 | 21,587 MiB | 85.9 | 21,545 MiB |
| 500K Plain, `--drafter none` | `tq3` | **122.3** | 20,595 MiB | **94.7** | 20,553 MiB |
| 1M Native Context, 802K depth | Plain `tq3`, `ctx=1,000,256` | **98.1** | 23,523 MiB | **75.9** | 23,481 MiB |

### RTX 4090 Speculative and Suffix Tree Drafters

Measured on RTX 4090 with `dense=int8`, `kv=tq4`, `ctx=512,000`, and unified 8-node tree verification. Throughput columns report decode `tok/s`.

| Drafter Mode | Short + Code | HumanEval | Math | Agent | Tok / Step | Draft VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Plain, `--drafter none` | 208.2 | 209.8 | 211.6 | 200.5 | 1.00 | 0 MiB |
| Suffix Tree, `--drafter suffix` | 231.6 | 253.6 | 229.4 | 229.6 | 1.24 | 0 MiB |
| Stock DSpark, `--drafter dspark` | 293.7 | 345.2 | 333.0 | 317.7 | 2.26 | 496 MiB |
| Hybrid, stock DSpark + Suffix | **302.6** | **357.9** | **336.0** | **331.3** | 2.37 | 496 MiB |
| Custom Claude-10K DSpark | 311.0 | **376.0** | **402.1** | **347.1** | 2.29 | 496 MiB |
| Claude-10K Hybrid + shortlist | **315.8** | 367.2 | 391.7 | 337.8 | 2.35 | 496 MiB |

Standalone `--drafter suffix` uses 0 MiB of extra VRAM and boosts HumanEval by 20.9% and Agent by 14.5% over plain decode on RTX 4090. Grafting live Tier-1 suffix branches onto stock DSpark with `--drafter hybrid` lifts every workload cleanly.

#### RTX 4090 Codebase Refactor and Cross-Session Tier-2 Corpus

Measured on RTX 4090 with `dense=int8` and `kv=tq4` across an in-file 512-token C++ refactor over `include/seppia/draft.h` and a 384-token cross-session coding prompt backed by an `mmap` Tier-2 suffix corpus built with `seppia suffix-build`.

| Drafter Mode | Refactor tok/s | Refactor Tok / Step | Tier-2 tok/s | Tier-2 Tok / Step |
|---|---:|---:|---:|---:|
| Plain, `--drafter none` | 202.2 | 1.00 | 209.4 | 1.00 |
| Suffix Tree Tier-1, 0 MiB | 359.8 | 2.38 | 219.9 | 1.14 |
| Suffix Tree Tier-1 + Tier-2, 0 MiB | 357.6 | 2.38 | 226.6 | 1.22 |
| Stock DSpark | 378.7 | 3.28 | 283.4 | 2.15 |
| Hybrid Tier-1, stock + Suffix | **386.1** | 3.35 | 304.7 | 2.45 |
| Hybrid Tier-1 + Tier-2, stock + Suffix | 383.7 | 3.35 | **312.4** | 2.51 |

### RTX 4090 TurboQuant KV Codec Scaling

Measured on RTX 4090 with `--drafter none`, `dense=int8`, `ctx=512,000`, and `runs=1`, plus native `1M` allocation at `ctx=1,000,256`.

| RTX 4090 Metric | `k8v4` | `int4` | `tq4` | `tq3` |
|---|---:|---:|---:|---:|
| KV footprint, KiB / token | 12.125 | 8.125 | 8.125 | **6.125** |
| 4K plain decode, tok/s | 201.5 | 201.8 | 201.7 | **203.8** |
| 32K plain decode, tok/s | 188.6 | 192.8 | 192.9 | **196.8** |
| 224K plain decode, tok/s | 127.0 | 145.1 | 145.0 | **157.0** |
| 500K plain decode, tok/s | 87.3 | 107.6 | 107.6 | **122.3** |
| 500K plain prefill, tok/s | 5,500 | 5,346 | 5,167 | 5,393 |
| 512K peak VRAM, MiB | 23,587 | 21,587 | 21,587 | **20,595** |
| 1M ctx decode at 802K, tok/s | OOM | OOM | OOM | **98.1** |
| 1M ctx peak VRAM, MiB | OOM | OOM | OOM | **23,523** |

At 500K plain decode on RTX 4090, `tq4` is 23.2% faster than `k8v4` while freeing 2,000 MiB of VRAM, and `tq3` is 40.0% faster while freeing 2,992 MiB. Under `tq3`, `ctx=1,000,256` fits natively in 23,523 MiB with zero host parking at 3,932 tok/s prefill and 98.1 tok/s decode at 801,758 prompt tokens.

### RTX 3090 TurboQuant KV Codec Scaling

Measured on RTX 3090 with `--drafter none`, `dense=int8`, `ctx=512,000`, and `runs=1`, plus native `1M` allocation at `ctx=1,000,256`.

| RTX 3090 Metric | `k8v4` | `int4` | `tq4` | `tq3` |
|---|---:|---:|---:|---:|
| KV footprint, KiB / token | 12.125 | 8.125 | 8.125 | **6.125** |
| 4K plain decode, tok/s | 154.2 | 154.6 | 152.7 | 152.8 |
| 32K plain decode, tok/s | 146.8 | 148.4 | 148.2 | **149.8** |
| 224K plain decode, tok/s | 101.1 | 114.4 | 112.8 | **119.9** |
| 500K plain decode, tok/s | 71.5 | 87.3 | 85.9 | **94.7** |
| 500K plain prefill, tok/s | 2,073 | 2,121 | 2,034 | 2,113 |
| 512K peak VRAM, MiB | 23,545 | 21,545 | 21,545 | **20,553** |
| 1M ctx decode at 802K, tok/s | OOM | OOM | OOM | **75.9** |
| 1M ctx peak VRAM, MiB | OOM | OOM | OOM | **23,481** |

At 500K plain decode on RTX 3090, `tq4` is 20.2% faster than `k8v4` while freeing 2,000 MiB of VRAM, and `tq3` is 32.5% faster while freeing 2,992 MiB. Under `tq3`, `ctx=1,000,256` fits natively in 23,481 MiB with zero host parking at 1,506 tok/s prefill and 75.9 tok/s decode at 801,758 prompt tokens.

### RTX 4090 SealKV Trellis-Coded KV Compression

[SealKV](https://arxiv.org/abs/2612.02036) combines a 128-token rotated BF16 sink, a 256-slot rollback-safe recent ring, 16-token block-mean subtraction, and CPTC L=10 tail-biting Viterbi coding across `seal4`, `seal42`, `seal3`, and `seal2`. Measured on RTX 4090 with `dense=int8`, `--drafter none`, and `ctx=512,000`; 4K logit fidelity compares against unquantized BF16 across 3.5K-token prompts plus 16 decode steps where over 90% of KV tokens reside in the sealed interior.

| Format | Bits / Val | KiB / Tok | 500K Decode tok/s | 512K Peak VRAM MiB | 4K Mean KL | 4K Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| `k8v4` | 6.06 | 12.125 | 87.7 | 23,587 | 0.003474 | 94.12% |
| `tq4` | 4.06 | 8.125 | 108.2 | 21,587 | 0.002057 | 97.06% |
| `tq3` | 3.06 | 6.125 | **122.3** | 20,595 | 0.011500 | 97.06% |
| `seal4` | 4.41 | 8.8125 | 99.1 | 21,963 | **0.001062** | **100.00%** |
| `seal42` | 3.41 | 6.8125 | 105.8 | 20,971 | 0.003492 | **100.00%** |
| `seal3` | 3.41 | 6.8125 | 100.1 | 20,971 | 0.002047 | 97.06% |
| `seal2` | **2.41** | **4.8125** | 109.2 | **19,979** | 0.004645 | 97.06% |

At 3.41 effective bits per value, `seal3` matches `tq4` 4K Mean KL while cutting 512K VRAM by 616 MiB. At 2.41 effective bits per value, `seal2` cuts 4K Mean KL by 59.6% relative to `tq3` while cutting 512K VRAM to 19,979 MiB and running 24.5% faster than `k8v4` at 500K depth. All four SealKV formats pass `seppia validate` with 0 speculative width-1 violations and 100% 32K needle recall.

#### RTX 4090 1M+ Native Context Capacity with SealKV

| Configuration | Context Limit | Peak VRAM | Free VRAM | Measured Depth Throughput |
|---|---:|---:|---:|---|
| `seal2` + Hybrid DSpark + Vision `int8` | 1,048,576 | 22,969 MiB | 1,595 MiB | 263.1 tok/s @ 4K, 186.8 @ 224K, 108.5 @ 802K |
| `seal2` plain `--ctx 1400000` | 1,400,000 | 23,911 MiB | 653 MiB | 12,762.5 tok/s prefill, 187.5 tok/s @ 4K |
| `seal3` plain `--ctx 1000256` | 1,000,256 | 23,975 MiB | 589 MiB | 12,761.9 tok/s prefill, 187.8 tok/s @ 4K |

Full codec details, prefill scaling, and quality tables live in [docs/sealkv.md](docs/sealkv.md).

### RTX 4090 Vision Tower

With `--vision --quant vision=int8`, the vision encoder streams 128-group W8A16 weights from pinned host RAM using single-launch [FlashAttention-2](https://arxiv.org/abs/2307.08691) and FP32 TwoSum LayerNorm. On RTX 4090, static vision VRAM drops from 610 MiB to 0.00 MiB, and encoding runs 2.07x to 4.83x faster than BF16 at 0.9993 to 0.9999 cosine similarity. Running 512K context with `k8v4`, DSpark, and `vision=int8` together fits in 23,837 to 24,007 MiB.

## Highlights

- Zero register spills across all 6,434 compiled `sm_86` and `sm_89` kernels with `STACK:0 LOCAL:0` verified via `cuobjdump`.
- Unified 8-node tree speculation combining [DSpark](https://arxiv.org/abs/2607.05147) with Tier-1 live and Tier-2 `mmap` [SuffixDecoding](https://arxiv.org/abs/2411.04975) via `--drafter suffix`, `--drafter dspark`, `--drafter hybrid`, `seppia suffix-build`, custom `--drafter-path`, and `--draft-shortlist`.
- [TurboQuant](https://arxiv.org/abs/2504.19874) Gaussian Lloyd-Max KV codecs: `tq4` matches `int4` decode speed with 15.0% lower KL drift from BF16, and `tq3` fits 1,000,256 context tokens in 22.97 GiB on RTX 4090 and 22.93 GiB on RTX 3090 with `--drafter none`.
- [SealKV](https://arxiv.org/abs/2612.02036) CPTC L=10 trellis-coded KV compression: `seal2` fits 1,048,576 context with Hybrid DSpark and Vision `int8` in 22,969 MiB or 1,400,000 plain context in 23,911 MiB on a single RTX 4090, while `seal3` matches `tq4` 4K Mean KL at 1M native context and `seal4` reaches 0.001062 4K Mean KL and 100% Top-1.
- OpenAI-compatible `/v1/chat/completions` streaming server, multi-turn GPU KV prefix reuse, and embedded Sfumato web UI with a 1-click Connect setup popup for Pi, OpenCode, Claude Code, Codex, and `curl`.
- Native Linux and Windows CUDA 12.8 portable builds with automatic host pinned-memory fallback.
- Pinned-host streaming vision tower using 0.00 MiB of permanent VRAM, running 512K context, DSpark, and vision together on a 24 GB GPU.
- On-disk quantized dense weight cache, pinned host-RAM KV parking, and optional NVMe KV spill.

## Build

Prebuilt portable Linux and Windows CUDA 12.8 binaries covering `sm_86`, `sm_89`, and `sm_120` with bundled CUDA runtime libraries are published on [GitHub Releases](https://github.com/sfumato-ai/seppia/releases/tag/v0.1.0).

```bash
curl -LO https://github.com/sfumato-ai/seppia/releases/download/v0.1.0/seppia-linux-x86_64.tar.gz
tar -xzf seppia-linux-x86_64.tar.gz
./bin/seppia --help
```

To build from source, requirements: CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 12.4+, or CUDA 12.8+ for conditional graph capture. Native Windows builds use Visual Studio 2022 MSVC, Ninja, and CUDA Toolkit 12.8+ with the same CMake presets, and automatically fall back to host pinned memory when VRAM headroom is tighter under WDDM. Python is only used by optional test and quality-gate scripts, never by the engine binary.

```bash
git clone https://github.com/sfumato-ai/seppia.git
cd seppia

# Single-architecture build: sm86 for RTX 3090, sm89 for RTX 4090, sm120 for RTX 5090
cmake --preset sm89
cmake --build --preset sm89 -j

# Multi-architecture build for sm_86, sm_89, and sm_120
cmake --preset dev
cmake --build --preset dev -j

# CPU unit tests without CUDA or a GPU
cmake --workflow --preset cpu-tests
```

Download the base checkpoint from Hugging Face:

```bash
huggingface-cli download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini
```

### Supported GPUs and Profile Defaults

| GPU | Arch | CMake Preset | Default Dense / KV | Default Context | Default Drafter | Embed Host | Default Vision |
|---|---|---|---|---:|---|---|---|
| RTX 3090 | `sm_86` | `sm86` | `int8` / `k8v4` | `auto` up to `512,000` | `dspark` | on | off |
| RTX 4090 | `sm_89` | `sm89` | `int8` / `k8v4` | `auto` up to `512,000` | `dspark` | on | off |
| RTX 5090 | `sm_120` | `sm120` | `fp8` / `fp8` | `262,144` | `dspark` | off | on |

## Usage

### Serve

Start the OpenAI-compatible server and built-in Sfumato chat UI on port `8003`:

```bash
# RTX 4090 with TurboQuant tq4 and Hybrid DSpark + Suffix Tree speculation
./build/sm89/seppia serve ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --drafter hybrid

# Zero-VRAM Suffix Tree speculation without loading neural drafter weights
./build/sm89/seppia serve ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --drafter suffix

# Custom DSpark weights, custom shortlist, Tier-2 suffix corpus, and zero-VRAM vision
./build/sm89/seppia serve ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4,vision=int8 \
  --drafter hybrid \
  --drafter-path /path/to/best_mtp.safetensors \
  --draft-shortlist /path/to/shortlist.bin \
  --suffix-corpus ./repo.suffix.bin \
  --vision

# 1M context + Hybrid DSpark + zero-VRAM Vision on a single 24 GB GPU with 2-bit SealKV
./build/sm89/seppia serve ./Inkling-2-Mini \
  --quant dense=int8,kv=seal2,vision=int8 \
  --drafter hybrid \
  --vision \
  --ctx 1048576

# 1M plain context with 3-bit SealKV, or use kv=seal2 --ctx 1400000 for 1.4M plain context
./build/sm89/seppia serve ./Inkling-2-Mini \
  --quant dense=int8,kv=seal3 \
  --drafter none \
  --ctx 1000256

# Serve a GGUF checkpoint with an optional vision mmproj sidecar
./build/sm89/seppia serve ./inkling-2-mini-q4_k.gguf \
  --vision \
  --vision-path ./mmproj-inkling-2-mini.gguf
```

### Build a Tier-2 Suffix Corpus

Index a codebase or prior session transcripts into a read-only `mmap` suffix corpus for `--drafter suffix` or `--drafter hybrid`:

```bash
./build/sm89/seppia suffix-build ./Inkling-2-Mini \
  --input ./include \
  --input ./src \
  --out ./repo.suffix.bin
```

Query the running server with any OpenAI client, the Connect popup in the web UI, or `curl`:

```bash
curl -s http://127.0.0.1:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Write a minimal CUDA vector add kernel."}],
    "max_tokens": 256
  }'
```

### Benchmark and Validate

```bash
# Run llm-serving-bench v3.3; prompt files auto-download on first run
./build/sm89/seppia bench ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --drafter hybrid \
  --suite v3

# Run plain long-context sweep at 4K, 32K, 224K, and 500K
./build/sm89/seppia bench ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --drafter none \
  --suite long \
  --lengths 4K,32K,224K,500K

# Direct C++ logit verification against a recorded BF16 reference
./build/sm89/seppia validate ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --compare-logits ./ref_bf16.bin

# Optional Python wrapper running full KL, Top-1, answer, and 4K/32K recall checks via seppia validate
python3 scripts/quality_gate.py \
  --binary ./build/sm89/seppia \
  --model ./Inkling-2-Mini \
  --quant dense=int8,kv=tq4 \
  --with-long
```

## Modes and Caches

### Serving Modes, Drafters, and KV Codecs

| Mode | CLI Flags | KV Size | 512K VRAM on 4090 | Best For |
|---|---|---:|---:|---|
| Plain decode, high fidelity | `--quant dense=int8,kv=k8v4 --drafter none` | 12.125 KiB/tok | 23,587 MiB | Baseline without speculation |
| Plain decode, TurboQuant 4-bit | `--quant dense=int8,kv=tq4 --drafter none` | 8.125 KiB/tok | 21,587 MiB | Long context, lower KL than `int4` |
| Plain decode, TurboQuant 3-bit | `--quant dense=int8,kv=tq3 --drafter none` | 6.125 KiB/tok | 20,595 MiB | Fastest 500K plain decode and 1M context |
| Native 1M context, TurboQuant 3-bit | `--quant dense=int8,kv=tq3 --drafter none --ctx 1000256` | 6.125 KiB/tok | 23,523 MiB at 1M | Fast plain 1M context on one 24 GB GPU |
| SealKV 3-bit, 1M high fidelity | `--quant dense=int8,kv=seal3 --drafter none --ctx 1000256` | 6.8125 KiB/tok | 23,975 MiB at 1M | 1M native context at `tq4`-grade KL |
| SealKV 2-bit, 1M + Hybrid + Vision | `--quant dense=int8,kv=seal2,vision=int8 --drafter hybrid --vision --ctx 1048576` | 4.8125 KiB/tok | 22,969 MiB at 1M | Full 1M multimodal speculative serving on 24 GB |
| SealKV 2-bit, 1.4M plain context | `--quant dense=int8,kv=seal2 --drafter none --ctx 1400000` | 4.8125 KiB/tok | 23,911 MiB at 1.4M | Maximum native context on one 24 GB GPU |
| Suffix Tree, zero draft VRAM | `--quant dense=int8,kv=tq4 --drafter suffix` | 8.125 KiB/tok | 21,587 MiB | Code refactors and verbatim edits with 0 MiB draft |
| Stock DSpark, default 4090 | `--quant dense=int8,kv=k8v4 --spec` | 12.125 KiB/tok | 23,839 MiB | Default balanced serving |
| Hybrid DSpark + Suffix Tree | `--quant dense=int8,kv=tq4 --drafter hybrid` | 8.125 KiB/tok | 22,083 MiB | Fast general, agent, and refactor serving |
| Custom DSpark + shortlist + Tier-2 | `--quant dense=int8,kv=tq4 --drafter hybrid --drafter-path <mtp> --draft-shortlist <bin> --suffix-corpus <bin>` | 8.125 KiB/tok | 22,083 MiB | Domain-tuned drafters and cross-session coding |
| Multimodal with vision | `--quant dense=int8,kv=tq4,vision=int8 --drafter hybrid --vision` | 8.125 KiB/tok | 22,083 MiB static | Images + 512K context + speculation on 24 GB |

### Memory Tiers and Caches

| Cache or Tier | CLI Flag | Storage | Role |
|---|---|---|---|
| Quantized dense weight cache | `--qcache-dir DIR`, `--no-qcache` | Local disk | Skips re-quantizing dense weights on boot; 1.50x faster startup on warm hit |
| GPU KV prefix reuse | Enabled automatically | GPU VRAM | Reuses matching prompt prefixes across turns; 84.0% reuse on 24-turn Agent suite |
| Pinned host-RAM KV parking | `--kv-host-budget SIZE\|auto\|off` | Pinned host RAM | Parks inactive conversation KV caches off GPU; controlled by `--min-park-tokens` |
| NVMe disk KV spill | `--kv-disk-dir DIR --kv-disk-budget SIZE` | Local NVMe | Optional cold tier for evicted parked KV sessions keyed by model and KV format |
| Tier-2 suffix corpus | `--suffix-corpus PATH` | Read-only `mmap` | Cross-session token suffix index built by `seppia suffix-build` |
| Host-pinned embedding table | `--embed-host`, `--no-embed-host` | Pinned host RAM | Keeps the BF16 token embedding table off VRAM on 24 GB GPUs |
| Streaming vision weights | `--vision --quant vision=int8` | Pinned host RAM | 2-stage ping-pong streaming keeps permanent vision VRAM at 0.00 MiB |

### Per-Component Quantization Formats

| Component | Supported `--quant` Formats | Notes |
|---|---|---|
| `dense` | `bf16`, `fp8`, `int8`, `int4`, `q4_0`, `q5_0`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_nl`, `iq4_xs`, `mxfp4` | Default `int8` on 3090 and 4090, `fp8` on 5090 |
| `kv` | `bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`, `seal4`, `seal42`, `seal3`, `seal2` | `tq4` and `tq3` apply Gaussian Lloyd-Max; `seal*` apply CPTC L=10 trellis coding |
| `vision` | `auto`, `bf16`, `fp8`, `int8` | 128-group W8A16 streaming encoder with FP32 TwoSum LayerNorm |

Run `seppia <command> --help` for the complete flag reference.

## Quality on RTX 4090

Full-vocabulary logit fidelity and long-context needle recall against unquantized BF16 across the 200,058-token vocabulary on RTX 4090 with `dense=int8`, measured by `scripts/quality_gate.py`. Lower KL divergence is closer to BF16. Higher Top-1 agreement and cosine similarity are better.

| KV Format | Mean KL | Max Stage KL | Top-1 Agreement | Cosine | Exact Answers | 4K & 32K Recall |
|---|---:|---:|---:|---:|---:|---:|
| `k8v4` | `0.00199` | `0.02889` | `98.15%` | `0.999814` | `8/8` | `2/2` |
| `int4` | `0.00327` | `0.04741` | `98.15%` | `0.999704` | `8/8` | `2/2` |
| `tq4` | `0.00278` | `0.04552` | `100.00%` | `0.999731` | `8/8` | `2/2` |
| `tq3` | `0.01205` | `0.10262` | `96.30%` | `0.999462` | `8/8` | `2/2` |
| Gate bar | `<= 0.02` | `<= 0.25` | `>= 92%` | `>= 0.995` | `8/8` | `2/2` |

`tq4` cuts Mean KL by 15.0% relative to `int4` at the same memory footprint and matches BF16 Top-1 on 54 of 54 checked steps. The table above reports Check 1 quantization fidelity and Check 3 long-context recall; Check 2 speculative invariance shows 1 to 3 preexisting `dense=int8` tie-margin flips across all four KV codecs.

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
| Inkling-2-Mini | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Target MoE multimodal model and DSpark drafter |
| SealKV | [arXiv:2612.02036](https://arxiv.org/abs/2612.02036) | CPTC L=10 trellis-coded `seal4`, `seal42`, `seal3`, and `seal2` KV codecs |
| TurboQuant | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) | Rotated Gaussian Lloyd-Max `tq4` and `tq3` KV codecs |
| DSpark | [arXiv:2607.05147](https://arxiv.org/abs/2607.05147) | Semi-autoregressive parallel block drafter with Markov head |
| SuffixDecoding | [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) | Shipped Tier-1 live and Tier-2 `mmap` suffix tree and hybrid speculation |
| FlashAttention-2 | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Single-launch tiled attention for prefill and vision encoder |
| llama.cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF container format compatibility |
| tela | [sfumato-ai/tela](https://github.com/sfumato-ai/tela) | Sibling C++20 and CUDA video and image inference engine |

## License

Built by Sfumato AI at [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia). Repository license terms are pending public release; Inkling-2-Mini model weights remain subject to their upstream Thinking Machines license.
