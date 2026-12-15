# SealKV in Seppia

Seppia implements [SealKV](https://arxiv.org/abs/2612.02036) in bare-metal C++20 and CUDA across four full-attention KV cache formats: `seal4`, `seal42`, `seal3`, and `seal2`. Select any format with `--quant kv=seal2` or `SEPPIA_KV=seal2`.

## Formats and Memory Footprint

On Inkling-2-Mini, only the 8 global full-attention visits use SealKV. The 40 sliding-window visits remain in BF16 at a fixed 160 MiB. Each sealed 16-token block stores 16 per-token bitstreams, 16 BF16 residual scales, and one shared 144-byte K+V block-mean record. All sealed formats also allocate a fixed 12 MiB rotated BF16 buffer for the 128-token prefix sink and 256-slot recent ring across the 8 full visits.

| Format | Key / Val Bits | Bytes / Tok / Head | Bits / Val | KiB / Tok | KV @ 512K | KV @ 1 Mi |
|---|---:|---:|---:|---:|---:|---:|
| `k8v4` | 8 / 4 | 194.0 | 6.0625 | 12.125 | 6,062.5 MiB | 12,416.0 MiB |
| `tq4` | 4 / 4 | 130.0 | 4.0625 | 8.125 | 4,062.5 MiB | 8,320.0 MiB |
| `tq3` | 3 / 3 | 98.0 | 3.0625 | 6.125 | 3,062.5 MiB | 6,272.0 MiB |
| `seal4` | 4 / 4 | 141.0 | 4.40625 | 8.8125 | 4,417.2 MiB | 9,034.9 MiB |
| `seal42` | 4 / 2 | 109.0 | 3.40625 | 6.8125 | 3,417.4 MiB | 6,987.2 MiB |
| `seal3` | 3 / 3 | 109.0 | 3.40625 | 6.8125 | 3,417.4 MiB | 6,987.2 MiB |
| `seal2` | 2 / 2 | 77.0 | 2.40625 | 4.8125 | 2,417.7 MiB | 4,939.4 MiB |

## Algorithm and CUDA Implementation

### Three-Region Cache and Rollback-Proof Ring

Each full-attention head partitions context into three disjoint regions:

1. A 128-token rotated BF16 prefix sink covering positions 0 through 127.
2. A sealed interior covering positions 128 through `M - 1` in complete 16-token blocks.
3. A 256-slot circular rotated BF16 recent ring covering positions `M` through `N - 1`.

To preserve speculative rollback safety for up to 8 verify tokens without modifying rollback state, the logical BF16 tail uses `W_eff = 240` tokens and seal distance `Delta = 208` inside the 256-slot physical ring. Every sealed block ends at least 193 tokens behind the decode frontier, leaving 10 untouched ring guard slots under worst-case `m = 8, commit = 1` rollback.

### Rotation, Block-Mean Subtraction, and CPTC L=10 Viterbi

Vectors are rotated by a normalized 128-dim Walsh-Hadamard transform with a fixed balanced sign vector. Each completed 16-token block computes its per-channel mean via a fixed pairwise FP32 summation tree for bitwise idempotency across prefill, extend, and decode recomputes. Means quantize to offset-binary INT4 with one BF16 scale per 16-token block. Residuals are normalized by population standard deviation against target standard deviation 2.0 and coded by a warp-specialized `L = 10` centered-boundary tail-biting Viterbi encoder with 12-step boundary padding.

The CPTC `L = 10` codebook hashes 10-bit sliding windows via `a0 = 0x39C0` and `a1 = 0x4E00` into a symmetric 64-entry E2M5 table. The 1,024-entry codebook has 127 distinct values, zero mean, standard deviation 2.000764, and range `[-6.75, +6.75]`. Every entry has at most 5 mantissa bits and is bit-exact in both FP16 and BF16.

### Consumer-GPU Attention Kernels

The paper H100 kernel replicates its BF16 LUT 32 times across 128 KiB of shared memory, which exceeds the 100 KiB per-CTA limit on RTX 3090, RTX 4090, and RTX 5090. Seppia packs adjacent codebook pairs into 4-byte bank words at `64 KiB` for `M <= 2` with zero bank conflicts, and falls back to a single `2 KiB` LUT for `M > 2` and prefill.

- `decode_seal` streams K and V half-blocks separately to eliminate register spills across `sm_86` and `sm_89` with `STACK:0 LOCAL:0`, decoding CPTC windows directly into `mma.m16n8k16` FP16 fragments and folding block means and per-token V scales in registers.
- `prefill_seal` runs BF16 FlashAttention on chunk 0 and cooperatively decodes 4 sealed blocks per CTA stage across 8 warps on continuation chunks.
- `seal_step` runs once at the top of `Decoder::decode`, reads `*pos_dev` on device with zero host sync, and captures cleanly inside CUDA graphs.
- `State` appends the 12 MiB sink and ring buffers to `checkpoint_parts`, giving bit-exact prefix extend, GPU checkpoint, and host-RAM or NVMe parking compatibility with zero changes to `src/tier/` or `src/engine/session.cpp`.

## Verified Quality on Inkling-2-Mini

Measured on RTX 4090 against unquantized BF16 with `dense=int8`. Short-suite fidelity uses `scripts/quality_gate.py`. Long-context logit fidelity uses `seppia validate` across two 3.5K-token prompts plus 16 greedy decode steps where over 90 percent of KV tokens reside in the sealed interior.

| Format | Bits / Val | Short Mean KL | 4K Mean KL | 4K Max KL | 4K Top-1 | 4K RMSE | 4K Cosine | Spec Width-1 Violations | 32K Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `k8v4` | 6.06 | - | 0.003474 | 0.06344 | 94.12% | 0.4335 | 0.999715 | - | - |
| `tq4` | 4.06 | 0.00278 | 0.002057 | 0.01961 | 97.06% | 0.4455 | 0.999671 | 1 | ok |
| `tq3` | 3.06 | 0.01205 | 0.011500 | 0.13740 | 97.06% | 0.6728 | 0.999338 | 2 | ok |
| `seal4` | 4.41 | 0.00150 | 0.001062 | 0.01254 | 100.00% | 0.3719 | 0.999797 | 0 | ok |
| `seal42` | 3.41 | 0.00150 | 0.003492 | 0.03230 | 100.00% | 0.4415 | 0.999761 | 0 | ok |
| `seal3` | 3.41 | 0.00150 | 0.002047 | 0.02561 | 97.06% | 0.3394 | 0.999836 | 0 | ok |
| `seal2` | 2.41 | 0.00150 | 0.004645 | 0.06692 | 97.06% | 0.3877 | 0.999769 | 0 | ok |

## RTX 4090 Long-Context Throughput

Measured apples-to-apples on RTX 4090 with `Inkling-2-Mini`, `dense=int8`, `--drafter none`, `--ctx 512000`, and `llm-serving-bench v3.3` long prompts.

| Format | Peak VRAM | 4K Prefill | 4K Decode | 32K Prefill | 32K Decode | 224K Prefill | 224K Decode | 500K Prefill | 500K Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `k8v4` | 23,587 MiB | 13,531.9 tok/s | 201.6 tok/s | 12,778.2 tok/s | 188.7 tok/s | 8,432.4 tok/s | 127.0 tok/s | 5,658.0 tok/s | 87.7 tok/s |
| `tq4` | 21,587 MiB | 13,569.7 tok/s | 201.9 tok/s | 12,598.2 tok/s | 193.2 tok/s | 7,867.7 tok/s | 137.3 tok/s | 5,130.3 tok/s | 108.2 tok/s |
| `tq3` | 20,595 MiB | 13,625.0 tok/s | 201.9 tok/s | 12,671.4 tok/s | 195.2 tok/s | 8,150.6 tok/s | 155.8 tok/s | 4,980.8 tok/s | 122.3 tok/s |
| `seal4` | 21,963 MiB | 12,858.9 tok/s | 196.9 tok/s | 10,938.9 tok/s | 185.8 tok/s | 5,434.9 tok/s | 135.6 tok/s | 3,129.4 tok/s | 99.1 tok/s |
| `seal42` | 20,971 MiB | 12,726.2 tok/s | 196.3 tok/s | 10,831.9 tok/s | 184.9 tok/s | 5,404.9 tok/s | 139.1 tok/s | 3,184.2 tok/s | 105.8 tok/s |
| `seal3` | 20,971 MiB | 12,651.4 tok/s | 196.3 tok/s | 10,676.8 tok/s | 185.7 tok/s | 5,256.3 tok/s | 135.8 tok/s | 3,077.5 tok/s | 100.1 tok/s |
| `seal2` | 19,979 MiB | 12,642.7 tok/s | 195.9 tok/s | 10,737.7 tok/s | 186.7 tok/s | 5,425.1 tok/s | 142.5 tok/s | 3,209.1 tok/s | 109.2 tok/s |

## 24 GB RTX 4090 Capacity Headlines

| Configuration | Context Limit | Peak VRAM | Free VRAM | Measured Depth Throughput |
|---|---:|---:|---:|---|
| `seal2` + Hybrid DSpark + Vision `int8` | 1,048,576 | 22,969 MiB | 1,595 MiB | 264.1 tok/s @ 32K, 186.8 tok/s @ 224K, 108.5 tok/s @ 802K |
| `seal2` plain `--ctx auto:2000000` | 1,381,328 | 23,831 MiB | 733 MiB | 12,703.3 tok/s prefill, 187.5 tok/s @ 4K |
| `seal2` plain `--ctx 1400000` | 1,400,000 | 23,911 MiB | 653 MiB | 12,762.5 tok/s prefill, 187.5 tok/s @ 4K |
| `seal3` plain `--ctx 1000256` | 1,000,256 | 23,975 MiB | 589 MiB | 12,761.9 tok/s prefill, 187.8 tok/s @ 4K |

## Qwen4-35B-A3B SealKV

Qwen4-35B-A3B is a 40-layer hybrid architecture with **10 full GQA+QSA attention layers** (`2` KV heads × `256` head dim) and **30 Gated DeltaNet (GDN) linear-attention layers** that carry fixed-size recurrent state rather than growing KV caches. Only the 10 full-attention layers allocate SealKV storage, keeping long-context VRAM growth small even at 224K+ tokens.

- **Unified tail-ring backup/restore:** Wide speculative verification and rollback share a single templated `gqa_seal_win_copy_kernel` (`src/kernels/attn/gqa_decode.cu`) to snapshot and restore the rotated BF16 SealKV tail window across all 10 full layers inside captured CUDA graphs with zero host synchronization.
- **Measured `v0.7.0` `UD-IQ4_XS` with `kv=seal2`:**

| GPU | Context | Peak VRAM | Plain Decode @ 224K | DFlash2 Code | Warm TTFT |
|---|---:|---:|---:|---:|---:|
| RTX 4090 | 224K | 20.48 GiB | 233.2 tok/s | 883.7 tok/s | 35 ms |
| RTX PRO 6000 Blackwell | 224K | 21.09 GiB | 308.8 tok/s | 1,088.9 tok/s | — |
