#!/usr/bin/env python3
"""Self-tests for scripts/gen_golden_logits.py (pure stdlib, zero GPU/PyTorch required)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_golden_logits as ggl  # noqa: E402


class GenGoldenLogitsTests(unittest.TestCase):
    def test_fingerprint_and_non_finite_rejection(self) -> None:
        logits = [-1.5, 0.25, 3.75, 1.10, -0.40, 2.05, 0.0, -2.25]
        fp = ggl.fingerprint_logits(logits, top_k=4)
        self.assertEqual(fp["top_ids"], [2, 5, 3, 1])
        self.assertEqual(len(fp["top_logits"]), 4)
        self.assertAlmostEqual(fp["top_logits"][0], 3.75, places=6)

        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                ggl.fingerprint_logits([0.0, bad, 1.0], top_k=2)

        with self.assertRaises(ValueError):
            ggl.fingerprint_logits([], top_k=2)

    def test_validate_golden_doc_accepts_valid_and_rejects_mutations(self) -> None:
        prompts = [{"name": "p1", "messages": [{"role": "user", "content": "hi"}]}]
        fp = ggl.fingerprint_logits([0.1, 2.5, -0.3, 1.2], top_k=4)
        dec = dict(fp, input_token=1, pos=3)
        doc = {
            "schema_version": 1,
            "family": "muse_glimmer",
            "checkpoint_id": "tiny_muse_glimmer_2l",
            "reference_oracle": "pytorch_fp32",
            "prompts_sha256": ggl.compute_prompts_sha256(prompts),
            "max_kl_budget": 0.005,
            "min_top1_agreement": 1.0,
            "cases": [
                {
                    "name": "p1",
                    "messages": prompts[0]["messages"],
                    "prompt_ids": [1, 2, 3],
                    "prefill": fp,
                    "decode": [dec],
                    "greedy_tokens": [1, 1],
                }
            ],
        }
        ggl.validate_golden_doc(doc)

        for mut in (
            lambda d: d.__setitem__("schema_version", 2),
            lambda d: d.__setitem__("family", "nonexistent_family"),
            lambda d: d.__setitem__("reference_oracle", "mystery_oracle"),
            lambda d: d.__setitem__("prompts_sha256", "z" * 64),
            lambda d: d.__setitem__("max_kl_budget", -0.1),
            lambda d: d.__setitem__("min_top1_agreement", 1.5),
            lambda d: d["cases"][0]["prefill"].__setitem__("logsumexp", float("nan")),
            lambda d: d["cases"][0]["prefill"]["top_logits"].__setitem__(0, float("inf")),
            lambda d: d["cases"][0].__setitem__("prompt_ids", []),
        ):
            bad = json.loads(json.dumps(doc))
            mut(bad)
            with self.assertRaises(ValueError):
                ggl.validate_golden_doc(bad)

    def test_tiny_gguf_roundtrip_reader_writer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_tiny_gguf_") as td:
            tmp = Path(td)
            mg_path = ggl.build_tiny_muse_glimmer_gguf(tmp / "mg.gguf")
            r_mg = ggl.GgufReader(mg_path)
            self.assertEqual(r_mg.kv["general.architecture"], "muse-glimmer")
            self.assertEqual(r_mg.kv["muse-glimmer.block_count"], 2)
            self.assertEqual(r_mg.kv["muse-glimmer.attention.sliding_window_pattern"], [True, False])
            self.assertIn("token_embd.weight", r_mg.tensors)
            self.assertIn("blk.0.attn_gate.weight", r_mg.tensors)
            self.assertIn("blk.1.post_ffw_norm.weight", r_mg.tensors)

            q35_path = ggl.build_tiny_qwen35_gguf(tmp / "q35.gguf")
            r_q35 = ggl.GgufReader(q35_path)
            self.assertEqual(r_q35.kv["general.architecture"], "qwen35moe")
            self.assertEqual(r_q35.kv["qwen35moe.block_count"], 2)
            self.assertEqual(r_q35.kv["qwen35moe.full_attention_interval"], 2)
            self.assertIn("blk.0.ssm_conv1d.weight", r_q35.tensors)
            self.assertIn("blk.0.ffn_gate_exps.weight", r_q35.tensors)
            self.assertIn("blk.1.attn_q_norm.weight", r_q35.tensors)

    def test_verify_committed_goldens_and_hf_manifest(self) -> None:
        self.assertEqual(ggl.main(["--verify-committed"]), 0)
        root = Path(__file__).resolve().parent.parent
        expected_goldens = [
            root / "tests" / "golden" / "logits" / "muse_glimmer" / "tiny_muse_glimmer_2l.json",
            root / "tests" / "golden" / "logits" / "qwen35" / "tiny_qwen35_2l.json",
        ]
        for path in expected_goldens:
            self.assertTrue(path.is_file(), f"missing golden {path}")
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc["reference_oracle"], "pytorch_fp32")
            self.assertEqual(len(doc["cases"]), 2)
        manifest_path = root / "tests" / "golden" / "hf_fixtures.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["files"]), 2)

    def test_seppia_bf16_eager_baseline_stamps_prompts_sha256(self) -> None:
        prompts = [{"name": "p1", "messages": [{"role": "user", "content": "hi"}]}]
        fp = ggl.fingerprint_logits([0.1, 2.5, -0.3, 1.2], top_k=4)
        raw_from_cli = {
            "schema_version": 1,
            "family": "unknown",
            "checkpoint_id": "model.gguf",
            "reference_oracle": "seppia_bf16_eager",
            "max_kl_budget": 0.005,
            "min_top1_agreement": 1.0,
            "cases": [
                {
                    "name": "p1",
                    "messages": prompts[0]["messages"],
                    "prompt_ids": [1, 2, 3],
                    "prefill": fp,
                    "decode": [dict(fp, input_token=1, pos=3)],
                    "greedy_tokens": [1, 1],
                }
            ],
        }
        with tempfile.TemporaryDirectory(prefix="seppia_eager_base_") as td:
            tmp = Path(td)
            prompts_path = tmp / "prompts.json"
            out_path = tmp / "out.json"
            prompts_path.write_text(json.dumps(prompts), encoding="utf-8")

            def fake_run(cmd: list[str], **_kw: object) -> mock.Mock:
                self.assertIn("--record-logits", cmd)
                out_path.write_text(json.dumps(raw_from_cli), encoding="utf-8")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(ggl.subprocess, "run", side_effect=fake_run):
                ggl.run_seppia_bf16_eager_baseline(
                    Path("seppia"),
                    Path("model.gguf"),
                    prompts_path,
                    out_path,
                    decode_steps=1,
                    family="qwen4",
                )
            stamped = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(stamped["prompts_sha256"], ggl.compute_prompts_sha256(prompts))
            self.assertEqual(stamped["family"], "qwen4")
            ggl.validate_golden_doc(stamped)


if __name__ == "__main__":
    unittest.main(verbosity=2)
