## Summary

<!-- Fixes #... / Refs #... -->
<!-- 1–2 sentences stating what changed and why. -->

## Reproducible CLI & Hardware

<!-- GPU model + exact seppia bench / validate / ppl / serve command (model, --quant, --ctx, --spec). -->

GPU: `<e.g. RTX 4090 24 GB / RTX 3090 24 GB / RTX 5090 32 GB>`

```bash
seppia bench /path/to/MODEL --quant dense=int8,kv=seal4 --ctx auto --spec --suite smoke
seppia validate /path/to/MODEL --quant dense=int8,kv=seal4 --compare-logits
```

## Before vs After Proof / Benchmarks

<!-- Identical model, quant, context length, prompt/suite, speculative mode, and GPU.
     Attach [seppia:perf] lines and validate --compare-logits / L0 parity results below. -->

| Metric | Before (`main`) | After (PR) | Delta |
|---|---:|---:|---:|
| Prefill (`tok/s`) | | | |
| Decode (`tok/s`) | | | |
| TTFT (`ms`) | | | |
| Peak VRAM (`GiB`) | | | |
| `validate --compare-logits` (`top1` / `KL`) | | | |

## Pre-PR Checklist

- [ ] Signed the [CLA](https://github.com/sfumato-ai/seppia/blob/main/CLA.md) (or ready to sign on the CLA bot comment)
- [ ] `python3 scripts/perf_lint.py --strict` passes (`0` violations)
- [ ] `python3 scripts/style_scan.py . --include-tests --strict` passes (`0` violations)
- [ ] `python3 scripts/check_spills.py <build_dir> --strict-hot` passes (`0` hot spills — required for `.cu`/`.cuh` changes)
- [ ] `cmake --workflow --preset cpu-tests` passes (+ `cpu-asan`/`cpu-tsan` for host/concurrency changes, `-L l0` & `scripts/check_cuda_sanitizers.py` for CUDA changes)
- [ ] Audited with [BIG_CHIEF_UNSLOP](https://github.com/sfumato-ai/seppia/blob/main/docs/HOUSE/BIG_CHIEF_UNSLOP.md) against [docs/CODING_STYLE.md](https://github.com/sfumato-ai/seppia/blob/main/docs/CODING_STYLE.md) when triggered (`>= 250` lines, `>= 5` files, or arch/API change)
- [ ] Third-party dependencies remain permissively licensed and documented in [THIRD_PARTY_NOTICES.txt](https://github.com/sfumato-ai/seppia/blob/main/THIRD_PARTY_NOTICES.txt) (if applicable)
