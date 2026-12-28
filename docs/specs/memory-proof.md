# Memory admission evidence for 0.8.4

The [design](memory-layout.md) has three separate obligations. Byte arithmetic must be correct for every input. Each owner must describe the allocations the loader and kernels actually request. The runtime must acquire the resources or refuse safely if conditions change. A successful arithmetic proof alone cannot certify a checkpoint, a CUDA driver or a future free-memory reading.

## Arithmetic proved on the production header

Run from the repository root with CBMC 6.11.0 on a 64-bit target.

```sh
python3 scripts/prove_memory_layout.py --cbmc /path/to/cbmc
```

The [harness](../../tests/formal/memory_cost.cpp) includes [the same functions used in production](../../include/seppia/memory_cost.h). Five independent symbolic unsigned 64-bit inputs cover every bit pattern. There is no sampling, input assumption or loop bound in these functions. The reference calculations use 128-bit intermediates. Each property runs separately and the driver requires an affirmative result for every discovered property. Solver errors, missing assertions and unknown results fail the run.

The Wave 1 CBMC 6.11.0 run after consolidating `compute_headroom`, `compute_pin_budget`, `compute_kv_extent`, `effective_vram_budget_bytes`, and `reconcile_pages` into `include/seppia/memory_cost.h` verified **34 contracts and 107 safety checks** (`141` total properties, fail-closed). The assertions cover the following claims.

1. Addition clamps to the representable maximum and subtraction clamps at zero. Clamping a diagnostic total never establishes that an allocation fits.
2. Where conversion ends before scratch and KV are allocated, the extra peak is the maximum of conversion and simultaneous scratch plus KV. This theorem requires that lifetime ordering.
3. For nonnegative byte requests, admission is equivalent to the unbounded sum of four simultaneous charges being at most the budget. The inductive proof below checks both false acceptances and false refusals.
4. For a positive request, affordability after intersecting the hardware floor and configured cap is equivalent to satisfying both inequalities independently. A zero cap disables that constraint. The configured allowance for context overhead belongs to policy. The theorem treats it as an input to the policy and makes no claim that it predicts driver use.
5. For a requested mapped extent T, existing mapping M and guaranteed reclaim R, the exact charge is max(0, T − M − R). It fits in F free bytes precisely when T ≤ M + R + F. If a positive charge is required, reducing it by one byte always fails. The reference computes the sums in 128 bits. This requires reclaimable bytes to be disjoint from both already free and already mapped bytes.

### Why the admission check cannot lose a byte

Let `F(B,a,b,c,d)` denote the production capacity predicate. CBMC establishes the base and step for arbitrary nonnegative 64-bit arguments.

```text
F(B,0,0,0,0) = true
F(B,a,b,c,d) = (a <= B) and F(B-a,b,c,d,0)
(a <= B and b <= B-a) = (a+b <= B)    # exact wide sum
```

Apply the second identity four times. Every successful subtraction occurs only after its operand fits. The remaining balance after each step is exactly the original budget minus the prefix sum. If any step fails, the prefix already exceeds the budget and all following charges are nonnegative. Conversely, if the full sum fits, each prefix fits, and the base case returns true. This proves equivalence even when the full sum would overflow a 64-bit accumulator. The proof covers five unconstrained words, equivalent to a domain of 2^320 assignments for this predicate. It does not enumerate those assignments.

## Same tests on the old and new implementations

The same [allocation boundary test](../../tests/cpu/core/layout_pack.cpp) runs against production headers and the production slot packer from each checkout. The reference computes available capacity and the remainder needed to reach the next alignment. It never uses the production alignment helper. It exercises every power-of-two alignment representable by a 64-bit unsigned integer, starts around the last possible aligned offset, nested allocations, both touching and disjoint lifetimes, and zero-byte requests.

| Revision | Checks | Alignment failures | Simultaneously live packing failures | Disjoint reuse failures |
| --- | ---: | ---: | ---: | ---: |
| `2db56b2d` (main and v0.8.3) | 14,400 | 188 | 2,221 | 0 |
| `aa4c755c` (incoming 0.8.4) | 14,400 | 188 | 2,221 | 0 |
| Rewritten allocation primitives (`79c20af1`) | 14,400 | 0 | 0 | 0 |

All three binaries compiled successfully. The two older binaries failed their assertions. The tests operate on offsets near the address limit and never allocate such buffers. These counterexamples prove incorrect handling of those inputs, without attributing a particular GPU slowdown to integer overflow.

Reproduce with `tree` pointing to each source tree and `out` to a separate output directory. Run from the checkout containing the test.

```sh
c++ -std=c++20 -O2 -Wall -Wextra -I"$tree/src" -I"$tree/include" -I"$tree/tests/common" \
    tests/cpu/core/layout_pack.cpp "$tree/src/core/layout.cpp" -o "$out/check-allocations"
"$out/check-allocations"
```

### Replaying drafter admission against production code

[The admission test](../../tests/cpu/gpu/admission_regressions.cpp) creates a real 17-tensor safetensors drafter and metadata for a target. It calls the CLI planning path with a controlled device snapshot. The fixture derives the minimum live and checkpoint ring cost from a 128-element head, two bytes per element, K and V, and two rings. This gives 1,024 bytes per additional token up to capacity. The assertion tracks differences, so other scratch space cannot hide an omitted ring.

| Revision | Passed out of 12 | Failed |
| --- | ---: | --- |
| `2db56b2d` | 3 | Both rings, ring slope, four invalid source cases, resolved graph, auto context, suffix |
| `aa4c755c` | 4 | Ring slope, four invalid source cases, resolved graph, auto context, suffix |
| `beb1fc14` with the test applied | 12 | None |

All three used byte-identical test code. Both historical tests reached their assertions after a successful build. In one controlled 1 GiB case, an older implementation admitted 51,728 tokens where 80,320 fit. Other tests caught the default suffix path displacing six 128 MiB expert slots even though it has no device allocation. The valid source, ring cap, and auto page boundary controls passed on every revision.

From the review checkout, use a fresh detached tree for each revision and apply only the test commit. The admission fixture uses the host-only planning path. Production CUDA sizing is checked separately.

```sh
git worktree add --detach "$tree" "$revision"
git show --format= e52d4075 -- CMakeLists.txt tests/cpu/gpu/admission_regressions.cpp | git -C "$tree" apply
(
    cd "$tree" &&
    cmake --preset cpu-tests -G Ninja &&
    cmake --build build-cpu --target test_gpu_admission_regressions &&
    ctest --test-dir build-cpu -V -R '^gpu_admission_regressions$'
)
```

### Why page rounding is per buffer

For a plane with stride s, page count p, allocation unit g and c independent buffers, the mapped extent is c × g × ceil(p × s / g). Linear allocations use g = 1. Sum the plane extents and the single fixed region. Zero-sized planes contribute zero. A page count fails on overflow before it can enter the fit search. All terms are nondecreasing. After testing a midpoint, every lower point fits if it fits, and every higher point fails if it fails. Choosing the upper midpoint ensures progress on a two-point interval and finds the last fitting page even across rounding plateaus. This reasoning requires an unchanged format, backing type and allocation unit for that search. A new search is required when the backing changes.

[The independent page reference](../../tests/cpu/gpu/kv_mapping.cpp) advances each simulated buffer one page at a time and commits additional blocks only on crossings. It scans every page to find the last one that fits. The [device test](../../tests/l0/vmm_elastic_kv.cpp) reads the backing actually committed by the driver-facing heap.

## Independent observations

The release evidence separates generated fixtures, runtime instrumentation and real checkpoint runs. The following are intermediate results before final integration.

| Check | Evidence | Limit |
| --- | --- | --- |
| Family configurations | 2,010,960 Cartesian cases over the six families in `planner_exhaustive` | Synthetic hardware and options exercise routing and invariants |
| Parser and storage | 24,552 GGUF probes plus 1,980 safetensors profiles | Fixture shapes are independently sized. Unsupported combinations must remain visible |
| KV backing | 1,715,472 VMM cases plus retained-chunk histories and 997,920 page boundaries | Generated histories cover different mapping units |
| KV admission and pool | 12,960 capacity decisions and 90,072 checkpoint boundaries | Exact equality and ±1 byte against separately mapped buffers |
| RTX 4090 VMM | 12 buffers, 33 page counts, 99 capacity checks. Observed peak 62,914,560 bytes, driver granularity 2,097,152 | Device replay also tests graph capture failure, shrink, regrowth and recovery |
| DFlash2 rings | 295,680 slot and context cases | Device allocations and concurrent execution need live checks |
| Regression gate | Synthetic slowdown, context loss, identity drift and nonfinite metrics | Requires comparable real runs to establish performance |

The six families are Qwen4, Qwen3.5, NemoChonk, DeepSeek, Inkling2 and Muse Glimmer. A fixture accepted by a metadata reader does not establish that the corresponding execution kernel exists. Runtime support requires the family, model format, KV format, drafter, vision and device combination to run. The report must separate passes, unsupported requests, resource refusals and untested combinations.

## Independent checks in other runtimes

- [llama.cpp allocation tests](https://github.com/ggml-org/llama.cpp/blob/6a72ead8115d17ffe8d37bd32d49cd1135548f96/tests/test-alloc.cpp#L252-L349) inspect allocated tensors and overlaps.
- [FlashInfer workspace tests](https://github.com/flashinfer-ai/flashinfer/blob/ae07c6e6485341b869bffceb985b33a7dfddbd41/tests/attention/test_workspace_size.py#L346-L444) execute the operation and compare its output with a reference.
- [vLLM memory tests](https://github.com/vllm-project/vllm/blob/804e731a41b1dcc4915cacbabf67484d4ac0cbf2/tests/utils_/test_mem_utils.py#L19-L74) create real allocations inside and outside the framework.
- [Blood GGUF tests](https://github.com/anomalyco/blood/blob/e833c51fa3b58365f58895118c1f11c963250b0d/pkg/gguf/gguf_tests.blood#L184-L210) exercise a tensor whose total element count is divisible by a block but whose rows are invalid.

## Outstanding release obligations

Re-run proofs and tests on the final tree. Reconcile retained and transient requests with allocation events independent of the planner. Exercise both sides of each allocation boundary, inject a failing allocation, check cleanup, and repeat prefill, verify, cache growth, dynamic image allocation and shutdown. A successful run must preserve explicit flags and the existing public API. The target devices are RTX 3090, RTX 4090, RTX 5090 and RTX PRO 6000. Hardware results must identify the actual OS, model, quantization, CUDA build and revision. A Linux reproduction leaves WSL2 unverified.
