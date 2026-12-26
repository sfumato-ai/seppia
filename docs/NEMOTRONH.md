# Nemotron-Labs Cascade 3 30B-A3B on one GPU

Seppia supports experimental single-GPU text generation with [NVIDIA's Cascade 3](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/69f8b672dd1512d2c3025183798d2276ef400c52). The tested checkpoint is [leventct's 4.50 bpw EXL3 SC-H8 conversion](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8/tree/e776cfd4361a83563554633360e9875053786152). The implementation is in `src/models/nemotronh` with the reusable projection kernel in `src/kernels/dense/mul1.cu`. It reads the original shards directly. Inference requires no Python, on-disk repack, ExLlama installation or model-supplied Python code.

## Hardware and build

The tested GeForce RTX 4080 reports **31.99 GiB** of device memory. The model occupies 17.75 GiB before KV, recurrent state, scratch or CUDA graphs. Full residency exceeds 16 GiB. Use host memory for compressed routed experts when VRAM is limited. On Windows, check system commit headroom as well as free VRAM. The driver charged roughly 19–20 GiB of system commit on this machine.

Build from source in a Visual Studio x64 developer shell with Ninja, CMake, MSVC and a CUDA toolkit on PATH. The measured Windows build used MSVC 19.42, CUDA 13.5, Release and SM89. These are PowerShell commands.

```powershell
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
cmake -S . -B build/sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/sm89 -j 3 --target seppia test_models_nemotronh test_text_tokenizer test_models_qwen4 test_fastpath_contracts test_kernels_mul1 test_kernels_nemotronh_mamba test_model_contract_nemotronh test_model_spec_nemotronh test_models_nemotronh_window test_kernels_moe_cache test_models_dflash2
```

Download the full target directory with the Hugging Face CLI. Keep the three shards, safetensors index, configuration, tokenizer files and chat template together. Use the directory as the model argument.

```powershell
$repo = "leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8"
$model = Join-Path $HOME "models/nc3-exl3"
hf download $repo --revision e776cfd4361a83563554633360e9875053786152 --local-dir $model
$exe = ".\build\sm89\seppia.exe"
& $exe plan $model --ctx 8192 --max-batch 1 --quant kv=bf16
```

## Run a real request

The examples use `validate --gen-tokens`, which calls the normal scheduler, sampler and `Engine::generate` without listening on a network port. `effort=none` renders a closed thinking block. The model's template otherwise supports an open thinking block. Greedy generation can differ when chunking changes the reduction order.

```powershell
$case = '[{"name":"product","prompt":"Define multiply(a, b) in Python. Just code.","effort":"none"}]'
[IO.File]::WriteAllText("$PWD/nc3-input.json", $case)
& $exe validate $model --ctx 8192 --prefill-chunk 128 --quant kv=bf16 --prompts nc3-input.json --gen-tokens 128 --temperature 0 --json nc3-output.json
(Get-Content -Raw nc3-output.json | ConvertFrom-Json).items[0].content
& $exe validate $model --ctx 8192 --prefill-chunk 128 --quant kv=bf16 --no-cuda-graphs --verify-path nc3-output.json
```

For multi-turn work, pass `--checkpoint-slots 4 --cache-isolation tenant --kv-disk off` and set a fixed context such as `--ctx 81920`. The static `plan --json` field `checkpoint_slots` indicates checkpoint capability. Read the live pool size from the startup log. The 80K run showed `slots=1 ckpt=4` and `kv_pages=5120/5120`. Check the per-request `reuse`, `reused` and `prefilled` counters for actual hits. On this family the default and `--checkpoint-slots 0` disable reuse. A positive count opts in to the existing VRAM prefix cache. The runtime can fit fewer slots than requested.

## Placement and drafting

All four modes use one GPU and one active slot. The following commands reuse the input above and keep the cache format constant. Check the budget with `plan` before running a large case.

```powershell
$draft = Join-Path $HOME "models/nc3-dflash2"
hf download leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw --revision 1db54525569d42d426526d58fb274b5eda44338e --local-dir $draft
$base = @("--ctx","8192","--prefill-chunk","128","--quant","kv=int8")
$gen = @("--prompts","nc3-input.json","--gen-tokens","128","--temperature","0")
$spill = @("--vram-budget","15360mb","--spill-mode","gpu","--moe-host-budget","1gb")
$spec = @("--drafter","dflash2","--drafter-path",$draft,"--draft-tokens","7")
& $exe plan $model @base @spill @spec
& $exe validate $model @base @gen               --json resident.json
& $exe validate $model @base @gen @spill        --json spill.json
& $exe validate $model @base @gen        @spec  --json draft.json
& $exe validate $model @base @gen @spill @spec  --json combined.json
```

**VRAM and RAM.** The budget constrains the model placement plan. CUDA context, driver allocations, the desktop and other users can take additional VRAM. For a nominal 16 GiB card start below 16 GiB, check `vram` in the per-request log and leave a margin. Use `--vram-budget 16gb` to test the literal planner limit on a larger card. A software cap cannot establish compatibility with every physical 16 GiB card.

* With enough VRAM all 2,944 routed expert slots stay resident. With spill, the router, shared experts, embeddings, head, Mamba, attention and **all expert arithmetic** stay on the same GPU. Spilled layers retain a smaller device cache. Decode remaps the top-six IDs per row and fetches missing compressed weights. The verifier splits those projections into groups that fit the live slots. Larger prefill batches stage the input and output banks in turn and reuse GPU scratch.
* With room for the full pinned mirror, omit `--moe-host-budget`. If the requested host budget fits a complete layer but cannot hold the mirror, the loader retains file mappings and a single pinned transfer window. On the tested target this window needs 828,116,992 bytes, about 790 MiB. Stream-ordered host callbacks copy compressed rows for misses, or a whole layer for grouped prefill. Keep the source files unchanged and available for the life of the process. File-backed pages can still consume substantial RAM. The cap applies to expert backing, separately from the OS file cache, upload scratch, draft selectors and KV parking.
* Inspect `gpu_expert_slots`, `spilled_layers`, `expert_backing`, `pinned_expert_bytes` and `expert_stage_bytes` in the log. A nonzero `expert_cache_misses` at shutdown proves the fetch path ran. Transfer and staging can dominate throughput on the windowed path.

**DFlash2.** Use the pinned [8-bit EXL3 drafter](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw/tree/1db54525569d42d426526d58fb274b5eda44338e). Its 46 projection matrices expand once on the GPU. The projection weights run in BF16 by default. Adding `--quant draft=int8` quantizes those projections to INT8 during loading. With INT8 draft weights, optional `SEPPIA_DFLASH2_HOST_CODEBOOKS=1` moves the candidate selector tables into 65 MiB of pinned RAM. These options leave the target weights and KV precision unchanged. Neither checkpoint needs repacking.

Five post-layer target activations (zero-based layers 20, 27, 34, 43 and 49) feed the five-layer draft model. A linear round verifies one anchor plus up to seven proposed tokens. By default Seppia chooses a width from estimated survival and cost, with step-cost ratio 0.095 and a zero-proposal cost ratio of 0.80. Use `--min-confidence 0` for a fixed upper width except at sequence or generation limits. Rejection restores the pre-round Mamba state and replays the committed prefix from stored projections. The logical KV length excludes rejected rows. The target verifies greedy and sampled proposals. Requests with forced tokens, constraints, logit modifiers or logprobs use single-row decoding. Check `spec_rounds` and `spec_accepted_tokens` in the output. A loaded draft alone gives no evidence of acceptance or a speedup.

For suffix matching alone, replace the entire draft argument list with `--drafter suffix --draft-tokens 7`. For the hybrid selector, change `dflash2` to `hybrid` and retain the draft path. Both use the same linear verifier. Tree verification, MTP, PLE, vision, model editing, additional GPUs, CPU expert execution and elastic KV growth are outside this implementation. Incompatible presets, draft layouts and quantizer overrides are rejected.

**Parking.** Use a positive checkpoint count and prefix sharing. Add `--kv-host-budget 512mb` for host parking. For disk persistence choose a private directory with `--kv-disk <directory> --kv-disk-budget 1gb` in place of `--kv-disk off`. A prefix has to reach the parking tier before it can be restored. Contiguous KV alone cannot resume the recurrent model. The parked record also carries recurrent state, logits and the active draft history. Check `reuse=parked` after evicting the live state. Draft precision and selector placement participate in the cache identity. The test below explicitly warms, closes and reopens the disk tier, then verifies a miss after changing draft precision.

## Computation and memory

* The preset has 52 blocks with 23 Mamba-2 mixers, 23 MoE layers and six causal GQA layers. Attention has 32 query heads and two KV heads of width 128, without rotary embedding. The loader checks the exact layer sequence, shapes, quantizer and multiplier. Other `nemotron_h` presets have no compatibility guarantee.
* Native `mul1` projections decode 3.5-, 4-, 5- and 8-bit circular trellises into FP16 MMA fragments. Each projection applies its own input and output scales and normalized 128-wide Hadamard transforms. Reductions use FP32 with BF16 activations. The routed intermediate uses 1,856 real channels in 1,920 stored lanes. The Mamba input uses 10,304 real channels in 10,368 stored lanes.
* The router selects six of 128 experts using sigmoid plus a correction term. It renormalizes the selected sigmoid values without the correction to sum to 2.5. The shared expert is added separately. The two MLP paths use squared ReLU. Input routing uses grouped tiles from 32 prompt rows onward.
* Each sequence has 23 sets of BF16 convolution history and FP32 temporal state. A checkpoint copies that state, the next-token logits and the logical position. The engine manages the matching GQA pages. Only a matching recurrent checkpoint or a valid continuation of the active slot permits reuse. Each target snapshot uses 49,606,656 bytes, about 47.31 MiB. With DFlash2 add a 10 MiB attention ring per snapshot plus metadata. Speculation also needs temporary state to roll back rejected rows. The KV payload below excludes snapshots, page tables and scratch. Pages contain 16 tokens.

| KV format | Bytes per token | 32 Ki tokens | 64 Ki tokens | 128 Ki tokens | 512 Ki tokens |
|---|---:|---:|---:|---:|---:|
| BF16 default | 6,144 | 192 MiB | 384 MiB | 768 MiB | 3,072 MiB |
| INT8 with FP16 scales per 32 values | 3,264 | 102 MiB | 204 MiB | 408 MiB | 1,632 MiB |
| FP8 E4M3 with per-head K and V scales | 3,168 | 99 MiB | 198 MiB | 396 MiB | 1,584 MiB |

The checkpoint declares a 1,048,576-token limit. The larger entries above are calculations. The longest measured prompt used 72,319 tokens. Prefer BF16 for validation. INT8 passed short numerical checks. FP8 remains experimental and showed a larger logit error in those tests.

## Regression checks

```powershell
$env:SEPPIA_MODEL_PATH = $model
ctest --test-dir build/sm89 -R '^(models_nemotronh|text_tokenizer|models_qwen4|fastpath_contracts|kernels_mul1|kernels_nemotronh_mamba|model_contract_nemotronh)$' --output-on-failure
& $exe validate $model --ctx 8192 --prefill-chunk 128 --quant kv=bf16 --prompts nc3-input.json --record-logits nc3.bin --decode-steps 8
& $exe validate $model --ctx 8192 --prefill-chunk 128 --quant kv=bf16 --compare-logits nc3.bin --no-cuda-graphs
```

The target contract test requires the pinned target via `SEPPIA_MODEL_PATH`. Check that it ran. It covers invalid requests, physical page copies and remapping for all three KV types, restoring state after unrelated input, cold sibling parity with matched splits, tenant isolation, cancellation during both phases, graph replay and repeated generation. The kernel tests compare against CPU oracles. For a memory check use `compute-sanitizer --tool memcheck --error-exitcode 64 build/sm89/test_kernels_mul1.exe --fast` and repeat with `test_kernels_nemotronh_mamba.exe`, `synccheck` and `racecheck`.

For speculative verification, set the two model directories and run the second L1 test. These commands opt into host and disk round trips, INT8 draft weights and pinned selectors. Omit the two budget variables to exercise the resident path. Omit the draft precision and selector variables to exercise BF16 with GPU selectors. Use a fresh shell for unrelated runs.

```powershell
$env:SEPPIA_MODEL_PATH = $model
$env:SEPPIA_DRAFTER_PATH = $draft
$env:SEPPIA_VRAM_BUDGET = "9216mb"
$env:SEPPIA_MOE_HOST_BUDGET = "1gb"
$env:SEPPIA_DRAFT_QUANT = "int8"
$env:SEPPIA_DFLASH2_HOST_CODEBOOKS = "1"
$env:SEPPIA_NC3_TEST_DISK = "1"
ctest --test-dir build/sm89 -R '^(model_spec_nemotronh|model_contract_nemotronh|models_nemotronh_window|kernels_moe_cache|models_dflash2)$' --output-on-failure
```

Check the test summary for skips. The default tests compare 96 generated tokens and final next-token logits against serial target decoding, exercise zero, partial and full acceptance, restore a wrapped ring, check masked sampling and cancellation, and compare 32 continuation tokens after a 512-token prefix restore. The disk option extends the prefix to 2,080 tokens to wrap the 2,048-token ring. Match prefill splits when comparing a parked continuation with cold generation. Different grouping can change floating-point results and draft acceptance.

Set `SEPPIA_NC3_TEST_GRAPHS=1` for the optional BF16 draft shape test. This runs real target and draft weights, forces different end-of-request limits and exercises all eight verifier widths and all seven shorter recurrent replays. Check for `verify_mask=255 rollback_mask=127`. A repeated 192-token request must match exactly and reuse its graphs. The full cold-to-warm delta measured on SM89 with host staging was 74 MiB. Seppia budgets 96 MiB for graph overhead when drafting and 64 MiB otherwise. The native validation interface returns a single row of logits. Only the internal speculative path owns a multi-row output buffer.
