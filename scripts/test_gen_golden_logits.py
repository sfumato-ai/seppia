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

    def test_tiny_gguf_roundtrip_reader_writer_all6(self) -> None:
        root = Path(__file__).resolve().parent.parent
        hf_manifest = json.loads((root / "tests" / "golden" / "hf_fixtures.json").read_text(encoding="utf-8"))
        hf_by_id = {entry["id"]: entry for entry in hf_manifest["files"]}
        with tempfile.TemporaryDirectory(prefix="seppia_tiny_gguf_") as td:
            tmp = Path(td)
            mg_path = ggl.build_tiny_gguf("muse_glimmer", tmp / "mg.gguf")
            r_mg = ggl.GgufReader(mg_path)
            self.assertEqual(r_mg.kv["general.architecture"], "muse-glimmer")
            self.assertEqual(r_mg.kv["muse-glimmer.block_count"], 2)
            self.assertEqual(r_mg.kv["muse-glimmer.attention.sliding_window_pattern"], [True, False])
            self.assertIn("token_embd.weight", r_mg.tensors)
            self.assertIn("blk.0.attn_gate.weight", r_mg.tensors)
            self.assertIn("blk.1.post_ffw_norm.weight", r_mg.tensors)
            self.assertEqual(mg_path.stat().st_size, hf_by_id["tiny_muse_glimmer_2l"]["size_bytes"])
            self.assertEqual(ggl.hashlib.sha256(mg_path.read_bytes()).hexdigest(), hf_by_id["tiny_muse_glimmer_2l"]["sha256"])

            q35_path = ggl.build_tiny_gguf("qwen35", tmp / "q35.gguf")
            r_q35 = ggl.GgufReader(q35_path)
            self.assertEqual(r_q35.kv["general.architecture"], "qwen35moe")
            self.assertEqual(r_q35.kv["qwen35moe.block_count"], 2)
            self.assertEqual(r_q35.kv["qwen35moe.full_attention_interval"], 2)
            self.assertIn("blk.0.ssm_conv1d.weight", r_q35.tensors)
            self.assertIn("blk.0.ffn_gate_exps.weight", r_q35.tensors)
            self.assertIn("blk.1.attn_q_norm.weight", r_q35.tensors)
            self.assertEqual(q35_path.stat().st_size, hf_by_id["tiny_qwen35_2l"]["size_bytes"])
            self.assertEqual(ggl.hashlib.sha256(q35_path.read_bytes()).hexdigest(), hf_by_id["tiny_qwen35_2l"]["sha256"])

            q4_path = ggl.build_tiny_gguf("qwen4", tmp / "q4.gguf")
            r_q4 = ggl.GgufReader(q4_path)
            self.assertEqual(r_q4.kv["general.architecture"], "qwen4exp")
            self.assertEqual(r_q4.kv["qwen4exp.block_count"], 2)
            self.assertEqual(r_q4.kv["qwen4exp.hyper_connection.count"], 4)
            self.assertIn("output_hc_norm.weight", r_q4.tensors)
            self.assertIn("output_hc_up.weight", r_q4.tensors)
            self.assertIn("blk.0.ssm_conv1d.weight", r_q4.tensors)
            self.assertIn("blk.1.attn_q_norm.weight", r_q4.tensors)
            self.assertIn("blk.0.ffn_gate_exps.weight", r_q4.tensors)

            nc_path = ggl.build_tiny_gguf("nemochonk", tmp / "nc.gguf")
            r_nc = ggl.GgufReader(nc_path)
            self.assertEqual(r_nc.kv["general.architecture"], "nemochonk")
            self.assertEqual(r_nc.kv["nemochonk.block_count"], 2)
            self.assertEqual(r_nc.kv["nemochonk.hyper_connection.count"], 3)
            self.assertIn("blk.0.ssm_a.weight", r_nc.tensors)
            self.assertIn("blk.1.indexer.attn_q_b.weight", r_nc.tensors)
            self.assertIn("blk.1.ffn_up_exps.weight", r_nc.tensors)

            ds_path = ggl.build_tiny_gguf("deepseek", tmp / "ds.gguf")
            r_ds = ggl.GgufReader(ds_path)
            self.assertEqual(r_ds.kv["general.architecture"], "deepseek41")
            self.assertEqual(r_ds.kv["deepseek41.block_count"], 2)
            self.assertEqual(r_ds.kv["deepseek41.hyper_connection.count"], 4)
            self.assertIn("blk.0.attn_q_a.weight", r_ds.tensors)
            self.assertIn("blk.0.attn_sinks.weight", r_ds.tensors)
            self.assertIn("blk.0.ffn_gate_exps.weight", r_ds.tensors)

            ink_path = ggl.build_tiny_gguf("inkling2", tmp / "ink.gguf")
            r_ink = ggl.GgufReader(ink_path)
            self.assertEqual(r_ink.kv["general.architecture"], "inkling2_loop")
            self.assertEqual(r_ink.kv["inkling2_loop.block_count"], 2)
            self.assertEqual(r_ink.kv["inkling2_loop.expert_count"], 8)
            self.assertIn("blk.0.attn_q_clip.weight", r_ink.tensors)
            self.assertIn("blk.0.attn_rel_bias.weight", r_ink.tensors)
            self.assertIn("blk.0.ffn_gate_exps.weight", r_ink.tensors)

    def test_verify_committed_goldens_all6_and_hf_manifest(self) -> None:
        self.assertEqual(ggl.main(["--verify-committed"]), 0)
        root = Path(__file__).resolve().parent.parent
        prompts = json.loads((root / "tests" / "golden" / "logits" / "prompts.json").read_text(encoding="utf-8"))
        expected_sha = ggl.compute_prompts_sha256(prompts)
        self.assertEqual(
            set(ggl.CANONICAL_FAMILIES),
            {"qwen35", "muse_glimmer", "qwen4", "nemochonk", "inkling2", "deepseek"},
        )
        expected_goldens = {
            "muse_glimmer": root / "tests" / "golden" / "logits" / "muse_glimmer" / "tiny_muse_glimmer_2l.json",
            "qwen35": root / "tests" / "golden" / "logits" / "qwen35" / "tiny_qwen35_2l.json",
            "qwen4": root / "tests" / "golden" / "logits" / "qwen4" / "tiny_qwen4_2l.json",
            "nemochonk": root / "tests" / "golden" / "logits" / "nemochonk" / "tiny_nemochonk_2l.json",
            "deepseek": root / "tests" / "golden" / "logits" / "deepseek" / "tiny_deepseek_2l.json",
            "inkling2": root / "tests" / "golden" / "logits" / "inkling2" / "tiny_inkling2_2l.json",
        }
        self.assertEqual(set(expected_goldens), set(ggl.CANONICAL_FAMILIES))
        for fam, path in expected_goldens.items():
            self.assertTrue(path.is_file(), f"missing golden {path}")
            doc = json.loads(path.read_text(encoding="utf-8"))
            ggl.validate_golden_doc(doc)
            self.assertEqual(doc["family"], fam)
            self.assertEqual(doc["checkpoint_id"], f"tiny_{fam}_2l")
            self.assertEqual(doc["reference_oracle"], "pytorch_fp32")
            self.assertEqual(doc["prompts_sha256"], expected_sha)
            self.assertEqual(len(doc["cases"]), 2)
            for case in doc["cases"]:
                self.assertEqual(case["prompt_ids"], ggl.render_tiny_prompt_ids(fam, case["messages"]))
                self.assertEqual(len(case["decode"]), 8)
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
