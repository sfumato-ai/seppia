#!/usr/bin/env python3
"""Self-tests for scripts/new_model.py; verifies exact layouts + style_scan & perf_lint pass."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
NEW_MODEL = SCRIPTS_DIR / "new_model.py"
STYLE_SCAN = SCRIPTS_DIR / "style_scan.py"
PERF_LINT = SCRIPTS_DIR / "perf_lint.py"

STUB_CPP = """\
namespace seppia {

int seed_value() {
    return 0;
}

}  // namespace seppia
"""


def seed_minimal_repo(root: Path) -> None:
    for rel in (
        "src/kernels/stub.cu",
        "src/nn/stub.cpp",
        "src/text/stub.cpp",
        "src/models/common/stub.cpp",
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(STUB_CPP, encoding="utf-8")


def run_cmd(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace")


def collect_model_and_test_files(root: Path, family: str) -> set[str]:
    found: set[str] = set()
    fam_dir = root / "src" / "models" / family
    if fam_dir.is_dir():
        for p in fam_dir.rglob("*"):
            if p.is_file():
                found.add(p.relative_to(root).as_posix())
    for ext in (".h", ".cpp"):
        syn = root / "tests" / "common" / "synthetic" / f"{family}{ext}"
        if syn.is_file():
            found.add(syn.relative_to(root).as_posix())
    return found


def assert_linters_clean(root: Path, label: str) -> None:
    ss = run_cmd([sys.executable, str(STYLE_SCAN), str(root), "--include-tests", "--strict", "--strict-cosmetic"])
    assert ss.returncode == 0, f"{label}: style_scan failed:\n{ss.stdout}\n{ss.stderr}"
    pl = run_cmd([sys.executable, str(PERF_LINT), "--strict", "--root", str(root)])
    assert pl.returncode == 0, f"{label}: perf_lint failed:\n{pl.stdout}\n{pl.stderr}"


def test_validation_and_dry_run() -> None:
    with tempfile.TemporaryDirectory(prefix="new_model_val_") as td:
        root = Path(td)
        for bad in ("common", "BadName", "1model", "foo-bar", "kernels"):
            proc = run_cmd([sys.executable, str(NEW_MODEL), bad, "--arch", "dense", "--root", str(root)])
            assert proc.returncode != 0, f"invalid family '{bad}' should fail, got rc=0"

        dry = run_cmd([
            sys.executable,
            str(NEW_MODEL),
            "solaris",
            "--arch",
            "dense",
            "--drafter",
            "dflash2",
            "--root",
            str(root),
            "--dry-run",
        ])
        assert dry.returncode == 0, f"dry-run failed:\n{dry.stdout}\n{dry.stderr}"
        assert not (root / "src" / "models" / "solaris").exists(), "dry-run must not write files"
        for marker in (
            "include/seppia/types.h",
            "src/models/common/model.h",
            "SEPPIA_RUNTIME_FAMILIES",
            "CMakeLists.txt",
            "seppia_models_probe",
            "seppia_models_common",
            "tests/common/synthetic/solaris.cpp",
            "tests/golden/logits/solaris/",
        ):
            assert marker in dry.stdout, f"missing registration snippet for {marker}"


def assert_template_invariants(
    root: Path, family: str, is_moe: bool, drafter: str = "none", multi_phase: bool = False
) -> None:
    fam_dir = root / "src" / "models" / family
    probe_cpp = (fam_dir / "probe.cpp").read_text(encoding="utf-8")
    assert probe_cpp.index(".chat_dialect") < probe_cpp.index(".probe_footprint"), (
        f"{family}: Family designated initializers must match declaration order"
    )
    assert "TensorNamingSchema" in probe_cpp, f"{family}: probe.cpp must emit TensorNamingSchema"
    assert "probe_standard_footprint(eff, k_schema)" in probe_cpp, (
        f"{family}: probe.cpp must call single-open probe_standard_footprint(eff, k_schema)"
    )
    assert "finalize_family_footprint(" in probe_cpp, (
        f"{family}: probe.cpp must call finalize_family_footprint()"
    )
    assert "FamilyCaps{" in probe_cpp and ".has_runtime = true" in probe_cpp, (
        f"{family}: probe.cpp must emit FamilyCaps with has_runtime = true"
    )
    for field in (".supports_lora =", ".supports_logprobs =", ".supported_kv_mask =", ".supported_drafter_mask ="):
        assert field in probe_cpp, f"{family}: probe.cpp must emit {field}"
    assert ".batch =" in probe_cpp and "nn::BatchSpec{" in probe_cpp, (
        f"{family}: probe.cpp must emit FamilyCaps::batch"
    )
    assert "standard_tensor_schema()" in probe_cpp, (
        f"{family}: probe.cpp must emit standard_tensor_schema()"
    )
    internal_h = (fam_dir / "internal.h").read_text(encoding="utf-8")
    assert "nn::RmsNorm<__nv_bfloat16>" in internal_h, f"{family}: RmsNorm must specify template arg"
    assert '#include "nn/batch.h"' in internal_h, f"{family}: must use shared nn/batch.h"
    assert f'#include "models/{family}/probe.h"' in internal_h, f"{family}: internal.h must include probe.h"
    assert "pick_step_row_bucket" not in internal_h, f"{family}: must not define per-family pick_step_row_bucket"
    assert "void warm_graphs(" in internal_h
    assert "finalize_reserve_bytes" not in internal_h
    assert "void clear_caches(bool graphs_only = false) override" in internal_h
    assert "class Model final : public models::Model" in internal_h, f"{family}: must use flat Model final : public models::Model"
    assert "cuda::GraphCache<nn::StepKey" in internal_h, f"{family}: must use cuda::GraphCache<nn::StepKey>"
    assert "models::PagedKv kv;" in internal_h and "models::KvSlots slots{};" in internal_h, (
        f"{family}: must hold flat PagedKv + KvSlots"
    )
    assert "StepGraphKey" not in internal_h, f"{family}: must not define legacy StepGraphKey"
    assert "void prefill(std::span<const PrefillRequest> reqs," in internal_h
    assert "const float* step_logits(std::span<const int32_t> tokens, int pos_tokens) override;" in internal_h
    load_cpp = (fam_dir / "load.cpp").read_text(encoding="utf-8")
    assert '#include "models/common/loader.h"' in load_cpp, f"{family}: load.cpp must include shared loader.h"
    family_cpp = (fam_dir / f"{family}.cpp").read_text(encoding="utf-8")
    assert "init_perf_gates(" in family_cpp, f"{family}: {family}.cpp must call init_perf_gates()"
    state_cpp = (fam_dir / "state.cpp").read_text(encoding="utf-8")
    assert "slot_caps().max_neural_slots" in state_cpp, f"{family}: sync_info must query dynamic slot_caps"
    assert "void Model::warm_graphs(" in state_cpp, f"{family}: state.cpp must implement warm_graphs"
    arch_h = (fam_dir / "arch.h").read_text(encoding="utf-8")
    assert "k_warm_seal_after" in arch_h and "warm_graph_profile(" in arch_h, (
        f"{family}: arch.h must define k_base_warm_flags with k_warm_seal_after and warm_graph_profile()"
    )
    assert "k_warm_dense_decode" not in arch_h, f"{family}: arch.h must not use removed k_warm_dense_decode"
    probe_cpp = (fam_dir / "probe.cpp").read_text(encoding="utf-8")
    assert ".warm_graph_profile = &warm_graph_profile" in probe_cpp, (
        f"{family}: probe.cpp must wire .warm_graph_profile"
    )
    assert "models::warm_runtime_graphs(" in state_cpp and "step_graphs_.set_max_entries(" in state_cpp, (
        f"{family}: warm_graphs must use models::warm_runtime_graphs and step_graphs_.set_max_entries"
    )
    prompt_cpp = (fam_dir / "prompt.cpp").read_text(encoding="utf-8")
    assert "text::ChatDialect d{};" in prompt_cpp, f"{family}: avoid -Wmissing-field-initializers on ChatDialect"
    syn_h = (root / "tests" / "common" / "synthetic" / f"{family}.h").read_text(encoding="utf-8")
    syn_cpp = (root / "tests" / "common" / "synthetic" / f"{family}.cpp").read_text(encoding="utf-8")
    assert f"const SyntheticFamily& {family}_synthetic() noexcept;" in syn_h
    assert f".id = models::ArchFamily::{family}" in syn_cpp
    assert not (root / "tests" / "cpu" / "models" / f"{family}.cpp").exists()
    if is_moe:
        assert not (fam_dir / "load_host.h").exists() and not (fam_dir / "load_host.cpp").exists()
        assert "plan.has_spilled_experts" in load_cpp and "plan.spill_experts" not in load_cpp
        fwd_file = fam_dir / ("decode.cpp" if multi_phase else "forward.cpp")
        fwd_src = fwd_file.read_text(encoding="utf-8")
        assert "kernels::moe::decode_chunk_limit(" in fwd_src, f"{family}: MoE scaffold must use SSOT decode_chunk_limit"
        assert "k_max_decode_m" not in fwd_src
    if drafter == "mtp":
        mtp_h = (fam_dir / "mtp.h").read_text(encoding="utf-8")
        assert "spec/mtp.h" in mtp_h and "spec::MtpBackend" in mtp_h
        assert not (fam_dir / "mtp" / "slots.cpp").exists()
        mtp_load = (fam_dir / "mtp" / "load.cpp").read_text(encoding="utf-8")
        assert "spec::mtp_kv_scratch_probe_tokens(" in mtp_load
        mtp_fwd = (fam_dir / "mtp" / "forward.cpp").read_text(encoding="utf-8")
        assert "spec::MtpDrafter" in mtp_fwd and "spec::SuffixHybridDrafter" in mtp_fwd
    if drafter != "none":
        assert "spec::PendingCommits" in internal_h
        spec_cpp = (fam_dir / "spec.cpp").read_text(encoding="utf-8")
        assert "spec::Verify::run(" in spec_cpp and "spec::VerifyModel" in spec_cpp


def test_scaffold_combinations_and_linters() -> None:
    cases = [
        (
            "dense_minimal",
            "acme",
            ["--arch", "dense"],
            {
                "src/models/acme/arch.h",
                "src/models/acme/probe.h",
                "src/models/acme/probe.cpp",
                "src/models/acme/prompt.h",
                "src/models/acme/prompt.cpp",
                "src/models/acme/names.h",
                "src/models/acme/names.cpp",
                "src/models/acme/acme.h",
                "src/models/acme/acme.cpp",
                "src/models/acme/internal.h",
                "src/models/acme/load.cpp",
                "src/models/acme/state.cpp",
                "src/models/acme/forward.cpp",
                "tests/common/synthetic/acme.h",
                "tests/common/synthetic/acme.cpp",
            },
        ),
        (
            "moe_mtp_vision_multiphase",
            "helios",
            ["--arch", "moe", "--drafter", "mtp", "--vision", "--multi-phase-forward"],
            {
                "src/models/helios/arch.h",
                "src/models/helios/probe.h",
                "src/models/helios/probe.cpp",
                "src/models/helios/prompt.h",
                "src/models/helios/prompt.cpp",
                "src/models/helios/names.h",
                "src/models/helios/names.cpp",
                "src/models/helios/helios.h",
                "src/models/helios/helios.cpp",
                "src/models/helios/internal.h",
                "src/models/helios/load.cpp",
                "src/models/helios/state.cpp",
                "src/models/helios/decode.cpp",
                "src/models/helios/prefill.cpp",
                "src/models/helios/mtp.h",
                "src/models/helios/mtp/load.cpp",
                "src/models/helios/mtp/forward.cpp",
                "src/models/helios/spec.cpp",
                "src/models/helios/vision.h",
                "src/models/helios/vision.cpp",
                "tests/common/synthetic/helios.h",
                "tests/common/synthetic/helios.cpp",
            },
        ),
        (
            "moe_dspark",
            "orion",
            ["--arch", "moe", "--drafter", "dspark"],
            {
                "src/models/orion/arch.h",
                "src/models/orion/probe.h",
                "src/models/orion/probe.cpp",
                "src/models/orion/prompt.h",
                "src/models/orion/prompt.cpp",
                "src/models/orion/names.h",
                "src/models/orion/names.cpp",
                "src/models/orion/orion.h",
                "src/models/orion/orion.cpp",
                "src/models/orion/internal.h",
                "src/models/orion/load.cpp",
                "src/models/orion/state.cpp",
                "src/models/orion/forward.cpp",
                "src/models/orion/dspark.h",
                "src/models/orion/dspark/load.cpp",
                "src/models/orion/dspark/forward.cpp",
                "src/models/orion/spec.cpp",
                "tests/common/synthetic/orion.h",
                "tests/common/synthetic/orion.cpp",
            },
        ),
        (
            "dense_dflash2_vision",
            "vega",
            ["--arch", "dense", "--drafter", "dflash2", "--vision"],
            {
                "src/models/vega/arch.h",
                "src/models/vega/probe.h",
                "src/models/vega/probe.cpp",
                "src/models/vega/prompt.h",
                "src/models/vega/prompt.cpp",
                "src/models/vega/names.h",
                "src/models/vega/names.cpp",
                "src/models/vega/vega.h",
                "src/models/vega/vega.cpp",
                "src/models/vega/internal.h",
                "src/models/vega/load.cpp",
                "src/models/vega/state.cpp",
                "src/models/vega/forward.cpp",
                "src/models/vega/spec.cpp",
                "src/models/vega/vision.h",
                "src/models/vega/vision.cpp",
                "tests/common/synthetic/vega.h",
                "tests/common/synthetic/vega.cpp",
            },
        ),
    ]

    for label, family, flags, expected in cases:
        with tempfile.TemporaryDirectory(prefix=f"new_model_{label}_") as td:
            root = Path(td)
            seed_minimal_repo(root)
            proc = run_cmd([sys.executable, str(NEW_MODEL), family, *flags, "--root", str(root)])
            assert proc.returncode == 0, f"{label}: scaffold failed:\n{proc.stdout}\n{proc.stderr}"
            got = collect_model_and_test_files(root, family)
            assert got == expected, f"{label}: file mismatch\n  missing={expected - got}\n  extra={got - expected}"
            drafter = flags[flags.index("--drafter") + 1] if "--drafter" in flags else "none"
            assert_template_invariants(
                root,
                family,
                is_moe=("moe" in flags),
                drafter=drafter,
                multi_phase=("--multi-phase-forward" in flags),
            )
            assert_linters_clean(root, label)

            dup = run_cmd([sys.executable, str(NEW_MODEL), family, *flags, "--root", str(root)])
            assert dup.returncode != 0, f"{label}: duplicate scaffold must fail cleanly"


def main() -> int:
    test_validation_and_dry_run()
    test_scaffold_combinations_and_linters()
    print("PASS test_new_model (5/5)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
