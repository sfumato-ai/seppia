# Contributing to Seppia

Thank you for your interest in contributing to **Seppia**!

## Contributor License Agreement (CLA)

Because Seppia is dual-licensed under the **Business Source License 1.1** (`LICENSE`) and paid Commercial Licenses, all external contributors must sign the [Sfumato AI Contributor License Agreement](CLA.md) before their pull request can be merged.

When you open a pull request, the CLA Assistant bot will comment automatically. To sign, simply reply on the PR with:

```text
I have read the CLA Document and I hereby sign the CLA
```

You only need to sign once; the CLA covers present and future contributions across `sfumato-ai` repositories.

## Before Opening a Pull Request

1. **Run CPU unit tests** (no GPU required):
   ```bash
   cmake --workflow --preset cpu-tests
   ```
2. **Run the static performance linter**:
   ```bash
   python3 scripts/perf_lint.py
   ```
3. **Keep third-party dependencies clean:** Do not vendor GPL/LGPL or non-commercial code. Any new third-party dependency must be permissively licensed (MIT, BSD, Apache-2.0) and documented in `THIRD_PARTY_NOTICES.txt`.
4. **Follow project guidelines:** Review [DESIGN.md](DESIGN.md) and [docs/CODING_STYLE.md](docs/CODING_STYLE.md).
