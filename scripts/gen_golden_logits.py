#!/usr/bin/env python3
"""Independent golden logit generator, tiny dynamic-dim GGUF fixture builder, and schema validator.

Pure Python stdlib for schema/fingerprint/GGUF I/O so lint self-tests run with zero third-party deps.
Imports PyTorch lazily only when executing `--oracle pytorch_fp32`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CANONICAL_FAMILIES: tuple[str, ...] = (
    "inkling2",
    "qwen35",
    "qwen4",
    "deepseek",
    "nemochonk",
    "muse_glimmer",
)

ALLOWED_ORACLES: tuple[str, ...] = (
    "pytorch_fp32",
    "hf_transformers",
    "llama_cpp",
    "seppia_bf16_eager",
)

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30

MUSE_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "<|start|>{{ m.role }}<|message|>{{ m.content }}<|eom|>"
    "{% endfor %}"
    "<|start|>assistant<|message|>"
)
QWEN35_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>"
    "{% endfor %}"
    "<|im_start|>assistant"
)


def gpt2_byte_encoder() -> list[str]:
    """Return the exact 256 GPT-2 byte-to-unicode symbols used by Seppia's GGUF tokenizer."""
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = 256
    out: list[str] = []
    for b in range(256):
        if b in direct:
            out.append(chr(b))
        else:
            out.append(chr(extra))
            extra += 1
    return out


def encode_byte_level_with_specials(text: str, special_map: dict[str, int]) -> list[int]:
    """Encode text into token IDs using exact special-token matching + raw UTF-8 byte IDs 0..255."""
    ordered = sorted(special_map.items(), key=lambda kv: -len(kv[0]))
    ids: list[int] = []
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for tok, tid in ordered:
            if text.startswith(tok, i):
                ids.append(tid)
                i += len(tok)
                matched = True
                break
        if not matched:
            for b in text[i].encode("utf-8"):
                ids.append(b)
            i += 1
    return ids


def render_tiny_prompt_ids(family: str, messages: list[dict[str, str]]) -> list[int]:
    if family == "muse_glimmer":
        parts = [f"<|start|>{m['role']}<|message|>{m['content']}<|eom|>" for m in messages]
        parts.append("<|start|>assistant<|message|>")
        specials = {
            "<|begin_of_text|>": 256,
            "<|end_of_text|>": 257,
            "<|eom|>": 258,
            "<|eot|>": 259,
            "<|start|>": 260,
            "<|message|>": 261,
            "<|patch|>": 262,
            "<|video|>": 263,
        }
        return encode_byte_level_with_specials("".join(parts), specials)
    if family == "qwen35":
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
        parts.append("<|im_start|>assistant")
        specials = {
            "<|im_start|>": 256,
            "<|im_end|>": 257,
            "<|endoftext|>": 258,
            "<think>": 259,
            "</think>": 260,
            "<|vision_start|>": 261,
            "<|vision_end|>": 262,
            "<|image_pad|>": 263,
            "<|video_pad|>": 264,
        }
        return encode_byte_level_with_specials("".join(parts), specials)
    raise ValueError(f"unsupported tiny fixture family: {family!r}")


def compute_prompts_sha256(prompts: Any) -> str:
    canonical = json.dumps(prompts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def fingerprint_logits(logits: list[float], top_k: int = 16) -> dict[str, Any]:
    """Compute exact FP64 logsumexp + top-k IDs and logits; fail closed on any non-finite value."""
    if not logits:
        raise ValueError("empty logits vector")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    vals = [float(v) for v in logits]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("non-finite logit cannot be fingerprinted")
    mx = max(vals)
    lse = mx + math.log(sum(math.exp(v - mx) for v in vals))
    k = min(top_k, len(vals))
    order = sorted(range(len(vals)), key=lambda idx: (-vals[idx], idx))[:k]
    return {
        "logsumexp": lse,
        "top_ids": order,
        "top_logits": [vals[idx] for idx in order],
    }


def _validate_stage(stage: Any, label: str) -> None:
    if not isinstance(stage, dict):
        raise ValueError(f"{label}: stage must be an object")
    for req in ("logsumexp", "top_ids", "top_logits"):
        if req not in stage:
            raise ValueError(f"{label}: missing required key {req!r}")
    lse = stage["logsumexp"]
    if isinstance(lse, bool) or not isinstance(lse, (int, float)) or not math.isfinite(float(lse)):
        raise ValueError(f"{label}: logsumexp must be finite number, got {lse!r}")
    ids = stage["top_ids"]
    vals = stage["top_logits"]
    if not isinstance(ids, list) or not isinstance(vals, list) or not ids or len(ids) != len(vals):
        raise ValueError(f"{label}: top_ids and top_logits must be non-empty equal-length lists")
    for tid in ids:
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
            raise ValueError(f"{label}: invalid top_id {tid!r}")
    for tv in vals:
        if isinstance(tv, bool) or not isinstance(tv, (int, float)) or not math.isfinite(float(tv)):
            raise ValueError(f"{label}: non-finite top_logit {tv!r}")


def validate_golden_doc(doc: Any) -> None:
    """Validate golden logit JSON document schema (fail closed)."""
    if not isinstance(doc, dict):
        raise ValueError("golden document must be a JSON object")
    if doc.get("schema_version") != 1:
        raise ValueError(f"unsupported schema_version: {doc.get('schema_version')!r}")
    fam = doc.get("family")
    if fam not in CANONICAL_FAMILIES:
        raise ValueError(f"unknown family {fam!r} (expected one of {CANONICAL_FAMILIES})")
    oracle = doc.get("reference_oracle")
    if oracle not in ALLOWED_ORACLES:
        raise ValueError(f"unknown reference_oracle {oracle!r} (expected one of {ALLOWED_ORACLES})")
    if not isinstance(doc.get("checkpoint_id"), str) or not doc["checkpoint_id"]:
        raise ValueError("missing non-empty checkpoint_id")
    psha = doc.get("prompts_sha256")
    if not isinstance(psha, str) or not HEX64_RE.fullmatch(psha):
        raise ValueError("prompts_sha256 must be 64-char lowercase hex sha256")
    max_kl = doc.get("max_kl_budget")
    if isinstance(max_kl, bool) or not isinstance(max_kl, (int, float)) or not math.isfinite(float(max_kl)) or float(max_kl) < 0.0:
        raise ValueError(f"invalid max_kl_budget: {max_kl!r}")
    min_top1 = doc.get("min_top1_agreement")
    if isinstance(min_top1, bool) or not isinstance(min_top1, (int, float)) or not (0.0 <= float(min_top1) <= 1.0):
        raise ValueError(f"invalid min_top1_agreement: {min_top1!r}")
    cases = doc.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list")
    for idx, c in enumerate(cases):
        if not isinstance(c, dict):
            raise ValueError(f"case[{idx}] must be an object")
        name = c.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"case[{idx}] missing name")
        pids = c.get("prompt_ids")
        if not isinstance(pids, list) or not pids or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in pids):
            raise ValueError(f"case {name!r}: prompt_ids must be a non-empty list of non-negative ints")
        _validate_stage(c.get("prefill"), f"case {name!r} prefill")
        dec = c.get("decode")
        if not isinstance(dec, list):
            raise ValueError(f"case {name!r}: decode must be a list")
        for sidx, step in enumerate(dec):
            _validate_stage(step, f"case {name!r} decode[{sidx}]")
            if "input_token" not in step or not isinstance(step["input_token"], int) or isinstance(step["input_token"], bool):
                raise ValueError(f"case {name!r} decode[{sidx}]: missing integer input_token")
        if "verify_m8" in c and c["verify_m8"] is not None:
            if not isinstance(c["verify_m8"], list):
                raise ValueError(f"case {name!r}: verify_m8 must be a list")
            for vidx, vstep in enumerate(c["verify_m8"]):
                _validate_stage(vstep, f"case {name!r} verify_m8[{vidx}]")


def _f32_to_bf16_u16(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    rounding = 0x7FFF + ((u >> 16) & 1)
    return (u + rounding) >> 16


def _bf16_u16_to_f32(val: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (val & 0xFFFF) << 16))[0]


def _det_weight_list(n: int, scale: float, salt: int) -> list[float]:
    """Deterministic splitmix64 weight stream in [-scale, +scale] (pure stdlib, portable)."""
    out: list[float] = []
    mask = (1 << 64) - 1
    s = (salt * 0xBF58476D1CE4E5B9) & mask
    for i in range(n):
        z = (((i + 1) * 0x9E3779B97F4A7C15) + s) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z ^= z >> 31
        u = ((z & 0xFFFF) / 32768.0) - 1.0
        out.append(scale * u)
    return out


class GgufWriter:
    """Minimal deterministic GGUF v3 writer (F32 + BF16 tensors, 32-byte aligned)."""

    def __init__(self) -> None:
        self._kvs: list[tuple[str, int, bytes]] = []
        self._tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add_str(self, key: str, val: str) -> None:
        self._kvs.append((key, GGUF_TYPE_STRING, self._pack_str(val)))

    def add_u32(self, key: str, val: int) -> None:
        self._kvs.append((key, GGUF_TYPE_UINT32, struct.pack("<I", val)))

    def add_f32(self, key: str, val: float) -> None:
        self._kvs.append((key, GGUF_TYPE_FLOAT32, struct.pack("<f", val)))

    def add_str_array(self, key: str, vals: list[str]) -> None:
        body = bytearray(struct.pack("<IQ", GGUF_TYPE_STRING, len(vals)))
        for s in vals:
            body.extend(self._pack_str(s))
        self._kvs.append((key, GGUF_TYPE_ARRAY, bytes(body)))

    def add_i32_array(self, key: str, vals: list[int]) -> None:
        body = struct.pack("<IQ", GGUF_TYPE_INT32, len(vals)) + struct.pack(f"<{len(vals)}i", *vals)
        self._kvs.append((key, GGUF_TYPE_ARRAY, body))

    def add_bool_array(self, key: str, vals: list[bool]) -> None:
        raw = bytes(1 if v else 0 for v in vals)
        body = struct.pack("<IQ", GGUF_TYPE_BOOL, len(vals)) + raw
        self._kvs.append((key, GGUF_TYPE_ARRAY, body))

    def add_tensor_f32(self, name: str, shape_row_major: tuple[int, ...], vals: list[float]) -> None:
        ne = tuple(reversed(shape_row_major))
        raw = struct.pack(f"<{len(vals)}f", *vals)
        self._tensors.append((name, ne, GGML_TYPE_F32, raw))

    def add_tensor_bf16(self, name: str, shape_row_major: tuple[int, ...], vals: list[float]) -> None:
        ne = tuple(reversed(shape_row_major))
        u16s = [_f32_to_bf16_u16(v) for v in vals]
        raw = struct.pack(f"<{len(u16s)}H", *u16s)
        self._tensors.append((name, ne, GGML_TYPE_BF16, raw))

    def write(self, path: Path) -> None:
        buf = bytearray()
        buf.extend(b"GGUF")
        buf.extend(struct.pack("<IQQ", 3, len(self._tensors), len(self._kvs)))
        for k, vtype, payload in self._kvs:
            buf.extend(self._pack_str(k))
            buf.extend(struct.pack("<I", vtype))
            buf.extend(payload)

        rel_offset = 0
        padded_chunks: list[bytes] = []
        for name, ne, ggml_type, raw in self._tensors:
            buf.extend(self._pack_str(name))
            buf.extend(struct.pack("<I", len(ne)))
            for d in ne:
                buf.extend(struct.pack("<Q", d))
            buf.extend(struct.pack("<IQ", ggml_type, rel_offset))
            pad = (-len(raw)) % 32
            padded = raw + (b"\x00" * pad)
            padded_chunks.append(padded)
            rel_offset += len(padded)

        hdr_pad = (-len(buf)) % 32
        buf.extend(b"\x00" * hdr_pad)
        for chunk in padded_chunks:
            buf.extend(chunk)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(buf))


class GgufReader:
    """Minimal GGUF v3 reader supporting F32 and BF16 tensors + metadata."""

    def __init__(self, path: Path) -> None:
        self._raw = path.read_bytes()
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, tuple[tuple[int, ...], int, int, int]] = {}
        self._parse()

    def _read_str(self, pos: int) -> tuple[str, int]:
        (n,) = struct.unpack_from("<Q", self._raw, pos)
        pos += 8
        return self._raw[pos : pos + n].decode("utf-8"), pos + n

    def _read_val(self, vtype: int, pos: int) -> tuple[Any, int]:
        scalar_fmts = {
            GGUF_TYPE_UINT8: "<B",
            GGUF_TYPE_INT8: "<b",
            GGUF_TYPE_UINT16: "<H",
            GGUF_TYPE_INT16: "<h",
            GGUF_TYPE_UINT32: "<I",
            GGUF_TYPE_INT32: "<i",
            GGUF_TYPE_FLOAT32: "<f",
            GGUF_TYPE_BOOL: "<?",
            GGUF_TYPE_UINT64: "<Q",
            GGUF_TYPE_INT64: "<q",
            GGUF_TYPE_FLOAT64: "<d",
        }
        if vtype in scalar_fmts:
            fmt = scalar_fmts[vtype]
            (val,) = struct.unpack_from(fmt, self._raw, pos)
            return val, pos + struct.calcsize(fmt)
        if vtype == GGUF_TYPE_STRING:
            return self._read_str(pos)
        if vtype == GGUF_TYPE_ARRAY:
            etype, count = struct.unpack_from("<IQ", self._raw, pos)
            pos += 12
            arr: list[Any] = []
            for _ in range(count):
                v, pos = self._read_val(etype, pos)
                arr.append(v)
            return arr, pos
        raise ValueError(f"unsupported GGUF value type {vtype}")

    def _parse(self) -> None:
        if self._raw[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
        ver, n_tensors, n_kv = struct.unpack_from("<IQQ", self._raw, 4)
        if ver != 3:
            raise ValueError(f"unsupported GGUF version {ver}")
        pos = 24
        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            (vtype,) = struct.unpack_from("<I", self._raw, pos)
            pos += 4
            val, pos = self._read_val(vtype, pos)
            self.kv[key] = val
        t_meta: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            (ndims,) = struct.unpack_from("<I", self._raw, pos)
            pos += 4
            ne = struct.unpack_from(f"<{ndims}Q", self._raw, pos)
            pos += 8 * ndims
            ggml_type, rel_off = struct.unpack_from("<IQ", self._raw, pos)
            pos += 12
            t_meta.append((name, tuple(reversed([int(d) for d in ne])), ggml_type, rel_off))
        align = int(self.kv.get("general.alignment", 32))
        data_start = ((pos + align - 1) // align) * align
        for name, shape, ggml_type, rel_off in t_meta:
            numel = 1
            for d in shape:
                numel *= d
            elem_b = 4 if ggml_type == GGML_TYPE_F32 else (2 if ggml_type == GGML_TYPE_BF16 else 0)
            if elem_b == 0:
                raise ValueError(f"unsupported ggml_type {ggml_type} for {name}")
            self.tensors[name] = (shape, ggml_type, data_start + rel_off, numel * elem_b)

    def read_tensor_f32_list(self, name: str) -> tuple[tuple[int, ...], list[float]]:
        shape, ggml_type, off, nbytes = self.tensors[name]
        if ggml_type == GGML_TYPE_F32:
            count = nbytes // 4
            return shape, list(struct.unpack_from(f"<{count}f", self._raw, off))
        if ggml_type == GGML_TYPE_BF16:
            count = nbytes // 2
            u16s = struct.unpack_from(f"<{count}H", self._raw, off)
            return shape, [_bf16_u16_to_f32(u) for u in u16s]
        raise ValueError(f"unsupported ggml_type {ggml_type}")


def build_tiny_muse_glimmer_gguf(out_path: Path) -> Path:
    """Build deterministic 2-layer dynamic-dim dense muse_glimmer GGUF (SWA+RoPE & full+NoPE)."""
    hidden = 256
    num_layers = 2
    q_heads = 4
    kv_heads = 2
    head_dim = 128
    inter = 512
    q_dim = q_heads * head_dim
    kv_dim = kv_heads * head_dim

    tokens = gpt2_byte_encoder() + [
        "<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>",
        "<|start|>", "<|message|>", "<|patch|>", "<|video|>",
        "<|unused0|>", "<|unused1|>", "<|unused2|>", "<|unused3|>",
        "<|unused4|>", "<|unused5|>", "<|unused6|>", "<|unused7|>",
    ]
    vocab = len(tokens)
    token_types = [1] * 256 + [3] * (vocab - 256)

    w = GgufWriter()
    w.add_str("general.architecture", "muse-glimmer")
    w.add_str("general.name", "seppia-tiny-muse-glimmer-2l")
    w.add_u32("muse-glimmer.block_count", num_layers)
    w.add_u32("muse-glimmer.embedding_length", hidden)
    w.add_u32("muse-glimmer.feed_forward_length", inter)
    w.add_u32("muse-glimmer.attention.head_count", q_heads)
    w.add_u32("muse-glimmer.attention.head_count_kv", kv_heads)
    w.add_u32("muse-glimmer.attention.key_length", head_dim)
    w.add_u32("muse-glimmer.vocab_size", vocab)
    w.add_u32("muse-glimmer.context_length", 2048)
    w.add_u32("muse-glimmer.attention.sliding_window", 32)
    w.add_f32("muse-glimmer.rope.freq_base", 500000.0)
    w.add_f32("muse-glimmer.rope.freq_base_swa", 500000.0)
    w.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_f32("muse-glimmer.attention.post_norm_rms_epsilon", 1e-8)
    w.add_f32("muse-glimmer.attention.qk_scale", 3.87)
    w.add_f32("muse-glimmer.logit_scale", 0.19611613513818404)
    w.add_f32("muse-glimmer.final_logit_softcapping", 20.0)
    w.add_bool_array("muse-glimmer.attention.sliding_window_pattern", [True, False])
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", token_types)
    w.add_u32("tokenizer.ggml.bos_token_id", 256)
    w.add_u32("tokenizer.ggml.eos_token_id", 257)
    w.add_u32("tokenizer.ggml.eot_token_id", 259)
    w.add_str("tokenizer.chat_template", MUSE_CHAT_TEMPLATE)

    w.add_tensor_bf16("token_embd.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.25, 11))
    w.add_tensor_f32("output_norm.weight", (hidden,), [1.0 + 0.05 * ((i % 7) - 3) for i in range(hidden)])
    w.add_tensor_bf16("output.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.45, 22))

    for l in range(num_layers):
        p = f"blk.{l}."
        s = 100 * (l + 1)
        w.add_tensor_f32(p + "attn_norm.weight", (hidden,), [1.0 + 0.02 * ((i + l) % 5) for i in range(hidden)])
        w.add_tensor_f32(p + "post_attention_norm.weight", (hidden,), [0.95 + 0.02 * ((i + l) % 5) for i in range(hidden)])
        w.add_tensor_f32(p + "ffn_norm.weight", (hidden,), [1.02 + 0.01 * ((i + l) % 5) for i in range(hidden)])
        w.add_tensor_f32(p + "post_ffw_norm.weight", (hidden,), [0.98 + 0.02 * ((i + l) % 5) for i in range(hidden)])
        w.add_tensor_bf16(p + "attn_q.weight", (q_dim, hidden), _det_weight_list(q_dim * hidden, 0.08, s + 1))
        w.add_tensor_bf16(p + "attn_k.weight", (kv_dim, hidden), _det_weight_list(kv_dim * hidden, 0.08, s + 2))
        w.add_tensor_bf16(p + "attn_v.weight", (kv_dim, hidden), _det_weight_list(kv_dim * hidden, 0.08, s + 3))
        w.add_tensor_bf16(p + "attn_gate.weight", (q_dim, hidden), _det_weight_list(q_dim * hidden, 0.08, s + 4))
        w.add_tensor_bf16(p + "attn_output.weight", (hidden, q_dim), _det_weight_list(hidden * q_dim, 0.08, s + 5))
        w.add_tensor_bf16(p + "ffn_gate.weight", (inter, hidden), _det_weight_list(inter * hidden, 0.08, s + 6))
        w.add_tensor_bf16(p + "ffn_up.weight", (inter, hidden), _det_weight_list(inter * hidden, 0.08, s + 7))
        w.add_tensor_bf16(p + "ffn_down.weight", (hidden, inter), _det_weight_list(hidden * inter, 0.08, s + 8))

    w.write(out_path)
    return out_path


def build_tiny_qwen35_gguf(out_path: Path) -> Path:
    """Build deterministic 2-layer dynamic-dim hybrid MoE+GDN qwen35 GGUF."""
    hidden = 256
    num_layers = 2
    full_interval = 2
    q_heads = 4
    kv_heads = 2
    head_dim = 128
    rotary_dim = 64
    gdn_k_heads = 2
    gdn_v_heads = 4
    gdn_hd = 128
    gdn_conv_k = 4
    gdn_qkv_dim = (2 * gdn_k_heads + gdn_v_heads) * gdn_hd
    gdn_val_dim = gdn_v_heads * gdn_hd
    experts = 8
    top_k = 2
    moe_inter = 128
    sh_inter = 128

    tokens = gpt2_byte_encoder() + [
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>",
        "</think>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
        "<|video_pad|>", "<|u0|>", "<|u1|>", "<|u2|>",
        "<|u3|>", "<|u4|>", "<|u5|>", "<|u6|>",
    ]
    vocab = len(tokens)
    token_types = [1] * 256 + [3] * (vocab - 256)

    w = GgufWriter()
    w.add_str("general.architecture", "qwen35moe")
    w.add_str("general.name", "seppia-tiny-qwen35-2l-moe-gdn")
    w.add_u32("qwen35moe.embedding_length", hidden)
    w.add_u32("qwen35moe.block_count", num_layers)
    w.add_u32("qwen35moe.context_length", 2048)
    w.add_u32("qwen35moe.attention.head_count", q_heads)
    w.add_u32("qwen35moe.attention.head_count_kv", kv_heads)
    w.add_u32("qwen35moe.attention.key_length", head_dim)
    w.add_u32("qwen35moe.expert_feed_forward_length", moe_inter)
    w.add_u32("qwen35moe.expert_shared_feed_forward_length", sh_inter)
    w.add_u32("qwen35moe.expert_count", experts)
    w.add_u32("qwen35moe.expert_used_count", top_k)
    w.add_u32("qwen35moe.vocab_size", vocab)
    w.add_u32("qwen35moe.rope.dimension_count", rotary_dim)
    w.add_f32("qwen35moe.rope.freq_base", 10000000.0)
    w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_u32("qwen35moe.full_attention_interval", full_interval)
    w.add_u32("qwen35moe.ssm.group_count", gdn_k_heads)
    w.add_u32("qwen35moe.ssm.time_step_rank", gdn_v_heads)
    w.add_u32("qwen35moe.ssm.state_size", gdn_hd)
    w.add_u32("qwen35moe.ssm.conv_kernel", gdn_conv_k)
    w.add_u32("qwen35moe.nextn_predict_layers", 0)
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str("tokenizer.ggml.pre", "qwen2")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", token_types)
    w.add_u32("tokenizer.ggml.eos_token_id", 257)
    w.add_str("tokenizer.chat_template", QWEN35_CHAT_TEMPLATE)

    w.add_tensor_bf16("token_embd.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.25, 31))
    w.add_tensor_f32("output_norm.weight", (hidden,), [1.0 + 0.03 * ((i % 5) - 2) for i in range(hidden)])
    w.add_tensor_bf16("output.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.15, 45))

    for l in range(num_layers):
        p = f"blk.{l}."
        s = 500 * (l + 1)
        w.add_tensor_f32(p + "attn_norm.weight", (hidden,), [1.0 + 0.02 * ((i + l) % 5) for i in range(hidden)])
        w.add_tensor_f32(p + "post_attention_norm.weight", (hidden,), [1.0 + 0.02 * ((i + l + 1) % 5) for i in range(hidden)])
        is_full = ((l + 1) % full_interval) == 0
        if is_full:
            q_rows = q_heads * head_dim * 2
            kv_rows = kv_heads * head_dim
            w.add_tensor_bf16(p + "attn_q.weight", (q_rows, hidden), _det_weight_list(q_rows * hidden, 0.08, s + 1))
            w.add_tensor_bf16(p + "attn_k.weight", (kv_rows, hidden), _det_weight_list(kv_rows * hidden, 0.08, s + 2))
            w.add_tensor_bf16(p + "attn_v.weight", (kv_rows, hidden), _det_weight_list(kv_rows * hidden, 0.08, s + 3))
            w.add_tensor_bf16(p + "attn_output.weight", (hidden, q_heads * head_dim), _det_weight_list(hidden * q_heads * head_dim, 0.08, s + 4))
            w.add_tensor_f32(p + "attn_q_norm.weight", (head_dim,), [1.0 + 0.02 * (i % 5) for i in range(head_dim)])
            w.add_tensor_f32(p + "attn_k_norm.weight", (head_dim,), [1.0 + 0.02 * ((i + 2) % 5) for i in range(head_dim)])
        else:
            w.add_tensor_bf16(p + "attn_qkv.weight", (gdn_qkv_dim, hidden), _det_weight_list(gdn_qkv_dim * hidden, 0.08, s + 11))
            w.add_tensor_bf16(p + "attn_gate.weight", (gdn_val_dim, hidden), _det_weight_list(gdn_val_dim * hidden, 0.08, s + 12))
            w.add_tensor_bf16(p + "ssm_beta.weight", (gdn_v_heads, hidden), _det_weight_list(gdn_v_heads * hidden, 0.10, s + 13))
            w.add_tensor_bf16(p + "ssm_alpha.weight", (gdn_v_heads, hidden), _det_weight_list(gdn_v_heads * hidden, 0.10, s + 14))
            w.add_tensor_f32(p + "ssm_conv1d.weight", (gdn_qkv_dim, gdn_conv_k), _det_weight_list(gdn_qkv_dim * gdn_conv_k, 0.15, s + 15))
            w.add_tensor_f32(p + "ssm_a", (gdn_v_heads,), [-0.45 - 0.1 * i for i in range(gdn_v_heads)])
            w.add_tensor_f32(p + "ssm_dt.bias", (gdn_v_heads,), [-0.2 + 0.05 * i for i in range(gdn_v_heads)])
            w.add_tensor_f32(p + "ssm_norm.weight", (gdn_hd,), [1.0 + 0.02 * (i % 4) for i in range(gdn_hd)])
            w.add_tensor_bf16(p + "ssm_out.weight", (hidden, gdn_val_dim), _det_weight_list(hidden * gdn_val_dim, 0.08, s + 16))

        w.add_tensor_bf16(p + "ffn_gate_inp.weight", (experts, hidden), _det_weight_list(experts * hidden, 0.80, s + 29))
        w.add_tensor_bf16(p + "ffn_gate_exps.weight", (experts, moe_inter, hidden), _det_weight_list(experts * moe_inter * hidden, 0.08, s + 22))
        w.add_tensor_bf16(p + "ffn_up_exps.weight", (experts, moe_inter, hidden), _det_weight_list(experts * moe_inter * hidden, 0.08, s + 23))
        w.add_tensor_bf16(p + "ffn_down_exps.weight", (experts, hidden, moe_inter), _det_weight_list(experts * hidden * moe_inter, 0.08, s + 24))
        w.add_tensor_bf16(p + "ffn_gate_shexp.weight", (sh_inter, hidden), _det_weight_list(sh_inter * hidden, 0.08, s + 25))
        w.add_tensor_bf16(p + "ffn_up_shexp.weight", (sh_inter, hidden), _det_weight_list(sh_inter * hidden, 0.08, s + 26))
        w.add_tensor_bf16(p + "ffn_down_shexp.weight", (hidden, sh_inter), _det_weight_list(hidden * sh_inter, 0.08, s + 27))
        w.add_tensor_bf16(p + "ffn_gate_inp_shexp.weight", (1, hidden), _det_weight_list(hidden, 0.15, s + 28))

    w.write(out_path)
    return out_path


def _torch_tensor(reader: GgufReader, name: str, torch_mod: Any) -> Any:
    shape, vals = reader.read_tensor_f32_list(name)
    return torch_mod.tensor(vals, dtype=torch_mod.float32).reshape(shape)


def _rms_norm_torch(x: Any, w: Any | None, eps: float, torch_mod: Any) -> Any:
    inv = torch_mod.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x * inv
    return y if w is None else y * w


def _rope_torch(x: Any, positions: Any, theta: float, rotary_dim: int, interleaved: bool, torch_mod: Any) -> Any:
    half = rotary_dim // 2
    idx = torch_mod.arange(half, dtype=torch_mod.float32)
    freqs = theta ** (-2.0 * idx / float(rotary_dim))
    angles = positions.to(torch_mod.float32)[:, None] * freqs[None, :]
    cos = torch_mod.cos(angles)[:, None, :]
    sin = torch_mod.sin(angles)[:, None, :]
    out = x.clone()
    if interleaved:
        x0 = x[..., 0:rotary_dim:2]
        x1 = x[..., 1:rotary_dim:2]
        out[..., 0:rotary_dim:2] = x0 * cos - x1 * sin
        out[..., 1:rotary_dim:2] = x0 * sin + x1 * cos
    else:
        x0 = x[..., :half]
        x1 = x[..., half:rotary_dim]
        out[..., :half] = x0 * cos - x1 * sin
        out[..., half:rotary_dim] = x0 * sin + x1 * cos
    return out


def _gqa_causal_attn_torch(q: Any, k: Any, v: Any, gate: Any, scale: float, window: int | None, torch_mod: Any) -> Any:
    T, Qh, D = q.shape
    KVh = k.shape[1]
    gqa = Qh // KVh
    k_rep = k.repeat_interleave(gqa, dim=1)
    v_rep = v.repeat_interleave(gqa, dim=1)
    scores = torch_mod.einsum("thd,shd->hts", q, k_rep) * scale
    rows = torch_mod.arange(T)[:, None]
    cols = torch_mod.arange(T)[None, :]
    mask = cols > rows
    if window is not None:
        mask = mask | ((rows - cols) >= window)
    scores = scores.masked_fill(mask[None, :, :], float("-inf"))
    probs = torch_mod.softmax(scores, dim=-1)
    out = torch_mod.einsum("hts,shd->thd", probs, v_rep)
    if gate is not None:
        out = out * torch_mod.sigmoid(gate)
    return out.reshape(T, Qh * D)


def run_pytorch_fp32_muse_glimmer(
    gguf_path: Path,
    prompts: list[dict[str, Any]],
    decode_steps: int = 8,
    top_k: int = 16,
) -> dict[str, Any]:
    """Independent PyTorch FP32 reference forward pass for muse_glimmer GGUF."""
    import torch

    r = GgufReader(gguf_path)
    num_layers = int(r.kv["muse-glimmer.block_count"])
    q_heads = int(r.kv["muse-glimmer.attention.head_count"])
    kv_heads = int(r.kv["muse-glimmer.attention.head_count_kv"])
    head_dim = int(r.kv["muse-glimmer.attention.key_length"])
    win = int(r.kv["muse-glimmer.attention.sliding_window"])
    rope_theta = float(r.kv.get("muse-glimmer.rope.freq_base_swa", r.kv["muse-glimmer.rope.freq_base"]))
    rms_eps = float(r.kv["muse-glimmer.attention.layer_norm_rms_epsilon"])
    post_eps = float(r.kv.get("muse-glimmer.attention.post_norm_rms_epsilon", 1e-8))
    qk_scale = float(r.kv.get("muse-glimmer.attention.qk_scale", 3.87))
    out_mult = float(r.kv.get("muse-glimmer.logit_scale", 0.19611613513818404))
    softcap = float(r.kv.get("muse-glimmer.final_logit_softcapping", 20.0))
    swa_pat = list(r.kv["muse-glimmer.attention.sliding_window_pattern"])

    embed = _torch_tensor(r, "token_embd.weight", torch)
    out_norm = _torch_tensor(r, "output_norm.weight", torch)
    lm_head = _torch_tensor(r, "output.weight", torch)
    blocks = []
    for l in range(num_layers):
        p = f"blk.{l}."
        blocks.append({
            "is_sliding": bool(swa_pat[l]),
            "attn_norm": _torch_tensor(r, p + "attn_norm.weight", torch),
            "post_attn_norm": _torch_tensor(r, p + "post_attention_norm.weight", torch),
            "ffn_norm": _torch_tensor(r, p + "ffn_norm.weight", torch),
            "post_ffn_norm": _torch_tensor(r, p + "post_ffw_norm.weight", torch),
            "wq": _torch_tensor(r, p + "attn_q.weight", torch),
            "wk": _torch_tensor(r, p + "attn_k.weight", torch),
            "wv": _torch_tensor(r, p + "attn_v.weight", torch),
            "wgate": _torch_tensor(r, p + "attn_gate.weight", torch),
            "wo": _torch_tensor(r, p + "attn_output.weight", torch),
            "wfg": _torch_tensor(r, p + "ffn_gate.weight", torch),
            "wfu": _torch_tensor(r, p + "ffn_up.weight", torch),
            "wfd": _torch_tensor(r, p + "ffn_down.weight", torch),
        })

    def forward_seq(tok_ids: list[int]) -> Any:
        t_idx = torch.tensor(tok_ids, dtype=torch.long)
        T = len(tok_ids)
        pos = torch.arange(T, dtype=torch.long)
        h = _rms_norm_torch(embed[t_idx], None, rms_eps, torch)
        scale = 1.0 / math.sqrt(float(head_dim))
        for blk in blocks:
            xn = _rms_norm_torch(h, blk["attn_norm"], rms_eps, torch)
            q = (xn @ blk["wq"].T).reshape(T, q_heads, head_dim)
            k = (xn @ blk["wk"].T).reshape(T, kv_heads, head_dim)
            v = (xn @ blk["wv"].T).reshape(T, kv_heads, head_dim)
            g = (xn @ blk["wgate"].T).reshape(T, q_heads, head_dim)
            q = _rms_norm_torch(q, None, rms_eps, torch) * qk_scale
            k = _rms_norm_torch(k, None, rms_eps, torch)
            if blk["is_sliding"]:
                q = _rope_torch(q, pos, rope_theta, head_dim, True, torch)
                k = _rope_torch(k, pos, rope_theta, head_dim, True, torch)
            attn_out = _gqa_causal_attn_torch(q, k, v, g, scale, win if blk["is_sliding"] else None, torch)
            sub = _rms_norm_torch(attn_out @ blk["wo"].T, blk["post_attn_norm"], post_eps, torch)
            h = h + sub
            xn = _rms_norm_torch(h, blk["ffn_norm"], rms_eps, torch)
            ffn = (torch.nn.functional.silu(xn @ blk["wfg"].T) * (xn @ blk["wfu"].T)) @ blk["wfd"].T
            h = h + _rms_norm_torch(ffn, blk["post_ffn_norm"], post_eps, torch)
        y = _rms_norm_torch(h[-1:], out_norm, rms_eps, torch)
        logits = (y @ lm_head.T)[0]
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits * (out_mult / softcap))
        else:
            logits = logits * out_mult
        return logits.tolist()

    return _collect_golden_cases("muse_glimmer", gguf_path.stem, prompts, decode_steps, top_k, forward_seq)


def run_pytorch_fp32_qwen35(
    gguf_path: Path,
    prompts: list[dict[str, Any]],
    decode_steps: int = 8,
    top_k: int = 16,
) -> dict[str, Any]:
    """Independent PyTorch FP32 reference forward pass for qwen35 hybrid MoE+GDN GGUF."""
    import torch

    r = GgufReader(gguf_path)
    num_layers = int(r.kv["qwen35moe.block_count"])
    full_iv = int(r.kv["qwen35moe.full_attention_interval"])
    q_heads = int(r.kv["qwen35moe.attention.head_count"])
    kv_heads = int(r.kv["qwen35moe.attention.head_count_kv"])
    head_dim = int(r.kv["qwen35moe.attention.key_length"])
    rotary_dim = int(r.kv["qwen35moe.rope.dimension_count"])
    rope_theta = float(r.kv["qwen35moe.rope.freq_base"])
    rms_eps = float(r.kv["qwen35moe.attention.layer_norm_rms_epsilon"])
    gdn_kh = int(r.kv["qwen35moe.ssm.group_count"])
    gdn_vh = int(r.kv["qwen35moe.ssm.time_step_rank"])
    gdn_hd = int(r.kv["qwen35moe.ssm.state_size"])
    gdn_ck = int(r.kv["qwen35moe.ssm.conv_kernel"])
    moe_top_k = int(r.kv["qwen35moe.expert_used_count"])

    embed = _torch_tensor(r, "token_embd.weight", torch)
    out_norm = _torch_tensor(r, "output_norm.weight", torch)
    lm_head = _torch_tensor(r, "output.weight", torch)
    blocks = []
    for l in range(num_layers):
        p = f"blk.{l}."
        is_full = ((l + 1) % full_iv) == 0
        blk: dict[str, Any] = {
            "is_full": is_full,
            "in_norm": _torch_tensor(r, p + "attn_norm.weight", torch),
            "post_norm": _torch_tensor(r, p + "post_attention_norm.weight", torch),
            "router_w": _torch_tensor(r, p + "ffn_gate_inp.weight", torch),
            "exp_g": _torch_tensor(r, p + "ffn_gate_exps.weight", torch),
            "exp_u": _torch_tensor(r, p + "ffn_up_exps.weight", torch),
            "exp_d": _torch_tensor(r, p + "ffn_down_exps.weight", torch),
            "sh_g": _torch_tensor(r, p + "ffn_gate_shexp.weight", torch),
            "sh_u": _torch_tensor(r, p + "ffn_up_shexp.weight", torch),
            "sh_d": _torch_tensor(r, p + "ffn_down_shexp.weight", torch),
            "sh_gate_inp": _torch_tensor(r, p + "ffn_gate_inp_shexp.weight", torch),
        }
        if is_full:
            blk.update({
                "wq": _torch_tensor(r, p + "attn_q.weight", torch),
                "wk": _torch_tensor(r, p + "attn_k.weight", torch),
                "wv": _torch_tensor(r, p + "attn_v.weight", torch),
                "wo": _torch_tensor(r, p + "attn_output.weight", torch),
                "q_norm": _torch_tensor(r, p + "attn_q_norm.weight", torch),
                "k_norm": _torch_tensor(r, p + "attn_k_norm.weight", torch),
            })
        else:
            blk.update({
                "qkv": _torch_tensor(r, p + "attn_qkv.weight", torch),
                "z": _torch_tensor(r, p + "attn_gate.weight", torch),
                "b": _torch_tensor(r, p + "ssm_beta.weight", torch),
                "a": _torch_tensor(r, p + "ssm_alpha.weight", torch),
                "conv_w": _torch_tensor(r, p + "ssm_conv1d.weight", torch),
                "a_log": _torch_tensor(r, p + "ssm_a", torch),
                "dt_bias": _torch_tensor(r, p + "ssm_dt.bias", torch),
                "norm_w": _torch_tensor(r, p + "ssm_norm.weight", torch),
                "out": _torch_tensor(r, p + "ssm_out.weight", torch),
            })
        blocks.append(blk)

    def forward_seq(tok_ids: list[int]) -> Any:
        t_idx = torch.tensor(tok_ids, dtype=torch.long)
        T = len(tok_ids)
        pos = torch.arange(T, dtype=torch.long)
        h = embed[t_idx].clone()
        scale = 1.0 / math.sqrt(float(head_dim))
        inv_sqrt_gd = 1.0 / math.sqrt(float(gdn_hd))
        key_dim = gdn_kh * gdn_hd

        for blk in blocks:
            xn = _rms_norm_torch(h, blk["in_norm"], rms_eps, torch)
            if blk["is_full"]:
                qg = (xn @ blk["wq"].T).reshape(T, q_heads, 2 * head_dim)
                q = _rms_norm_torch(qg[..., :head_dim], blk["q_norm"], rms_eps, torch)
                gate = qg[..., head_dim:]
                k = _rms_norm_torch((xn @ blk["wk"].T).reshape(T, kv_heads, head_dim), blk["k_norm"], rms_eps, torch)
                v = (xn @ blk["wv"].T).reshape(T, kv_heads, head_dim)
                q = _rope_torch(q, pos, rope_theta, rotary_dim, False, torch)
                k = _rope_torch(k, pos, rope_theta, rotary_dim, False, torch)
                attn_out = _gqa_causal_attn_torch(q, k, v, gate, scale, None, torch)
                h = h + (attn_out @ blk["wo"].T)
            else:
                qkv_raw = xn @ blk["qkv"].T
                z = (xn @ blk["z"].T).reshape(T, gdn_vh, gdn_hd)
                b_proj = xn @ blk["b"].T
                a_proj = xn @ blk["a"].T
                pad_z = torch.zeros((gdn_ck - 1, qkv_raw.shape[1]), dtype=torch.float32)
                padded = torch.cat([pad_z, qkv_raw], dim=0)
                conv_out = torch.zeros_like(qkv_raw)
                for tap in range(gdn_ck):
                    conv_out = conv_out + padded[tap : tap + T, :] * blk["conv_w"][:, tap][None, :]
                conv_out = torch.nn.functional.silu(conv_out)
                q_all = conv_out[:, :key_dim].reshape(T, gdn_kh, gdn_hd)
                k_all = conv_out[:, key_dim : 2 * key_dim].reshape(T, gdn_kh, gdn_hd)
                v_all = conv_out[:, 2 * key_dim :].reshape(T, gdn_vh, gdn_hd)

                # HeadMap::tiled: hk = hv % gdn_kh, a_is_neg_exp = True
                state = torch.zeros((gdn_vh, gdn_hd, gdn_hd), dtype=torch.float32)
                gdn_out = torch.zeros((T, gdn_vh, gdn_hd), dtype=torch.float32)
                for t in range(T):
                    for hv in range(gdn_vh):
                        hk = hv % gdn_kh
                        qv = q_all[t, hk]
                        kv = k_all[t, hk]
                        vv = v_all[t, hv]
                        qv = qv * torch.rsqrt((qv * qv).sum() + 1e-6) * inv_sqrt_gd
                        kv = kv * torch.rsqrt((kv * kv).sum() + 1e-6)
                        g_val = blk["a_log"][hv] * torch.nn.functional.softplus(a_proj[t, hv] + blk["dt_bias"][hv])
                        decay = torch.exp(g_val)
                        beta_t = torch.sigmoid(b_proj[t, hv])
                        s_dec = state[hv] * decay
                        kv_mem = s_dec @ kv
                        delta = (vv - kv_mem) * beta_t
                        state[hv] = s_dec + torch.outer(delta, kv)
                        gdn_out[t, hv] = state[hv] @ qv
                gated = _rms_norm_torch(gdn_out, blk["norm_w"], rms_eps, torch) * torch.nn.functional.silu(z)
                h = h + (gated.reshape(T, gdn_vh * gdn_hd) @ blk["out"].T)

            xn2 = _rms_norm_torch(h, blk["post_norm"], rms_eps, torch)
            r_probs = torch.softmax(xn2 @ blk["router_w"].T, dim=-1)
            top_w, top_i = torch.topk(r_probs, moe_top_k, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            moe_out = torch.zeros_like(xn2)
            for t in range(T):
                xt = xn2[t]
                for k_i in range(moe_top_k):
                    eid = int(top_i[t, k_i].item())
                    wt = top_w[t, k_i]
                    e_mid = torch.nn.functional.silu(xt @ blk["exp_g"][eid].T) * (xt @ blk["exp_u"][eid].T)
                    moe_out[t] = moe_out[t] + wt * (e_mid @ blk["exp_d"][eid].T)
            sh_mid = torch.nn.functional.silu(xn2 @ blk["sh_g"].T) * (xn2 @ blk["sh_u"].T)
            sh_out = sh_mid @ blk["sh_d"].T
            sh_gate = torch.sigmoid(xn2 @ blk["sh_gate_inp"].T)
            h = h + moe_out + sh_gate * sh_out

        y = _rms_norm_torch(h[-1:], out_norm, rms_eps, torch)
        return (y @ lm_head.T)[0].tolist()

    return _collect_golden_cases("qwen35", gguf_path.stem, prompts, decode_steps, top_k, forward_seq)


def _collect_golden_cases(
    family: str,
    checkpoint_id: str,
    prompts: list[dict[str, Any]],
    decode_steps: int,
    top_k: int,
    forward_seq: Any,
) -> dict[str, Any]:
    cases_out: list[dict[str, Any]] = []
    for item in prompts:
        name = str(item["name"])
        messages = item.get("messages") or [{"role": "user", "content": str(item["prompt"])}]
        prompt_ids = render_tiny_prompt_ids(family, messages)
        seq = list(prompt_ids)
        pre_logits = forward_seq(seq)
        pre_fp = fingerprint_logits(pre_logits, top_k=top_k)
        next_tok = int(pre_fp["top_ids"][0])

        dec_steps: list[dict[str, Any]] = []
        greedy_tokens = [next_tok]
        for s in range(decode_steps):
            pos = len(seq)
            seq.append(next_tok)
            dec_logits = forward_seq(seq)
            fp = fingerprint_logits(dec_logits, top_k=top_k)
            fp["input_token"] = next_tok
            fp["pos"] = pos
            dec_steps.append(fp)
            next_tok = int(fp["top_ids"][0])
            greedy_tokens.append(next_tok)

        cases_out.append({
            "name": name,
            "messages": messages,
            "prompt_ids": prompt_ids,
            "prefill": pre_fp,
            "decode": dec_steps,
            "greedy_tokens": greedy_tokens,
        })

    doc = {
        "schema_version": 1,
        "family": family,
        "checkpoint_id": checkpoint_id,
        "reference_oracle": "pytorch_fp32",
        "prompts_sha256": compute_prompts_sha256(prompts),
        "max_kl_budget": 0.005,
        "min_top1_agreement": 1.0,
        "cases": cases_out,
    }
    validate_golden_doc(doc)
    return doc


def run_seppia_bf16_eager_baseline(
    seppia_bin: Path,
    model_path: Path,
    prompts_path: Path,
    out_path: Path,
    decode_steps: int = 8,
    family: str | None = None,
) -> None:
    """Record a quant/graph/spec regression baseline via real seppia validate flags."""
    cmd = [
        str(seppia_bin),
        "validate",
        str(model_path),
        "--quant",
        "dense=bf16,kv=bf16",
        "--drafter",
        "none",
        "--no-cuda-graphs",
        "--record-logits",
        str(out_path),
        "--prompts",
        str(prompts_path),
        "--decode-steps",
        str(decode_steps),
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"seppia validate --record-logits failed (rc={proc.returncode}): {proc.stderr[-500:]}")
    if out_path.suffix.lower() == ".json":
        prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        doc["prompts_sha256"] = compute_prompts_sha256(prompts)
        if family and doc.get("family") in (None, "", "unknown"):
            doc["family"] = family
        validate_golden_doc(doc)
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def verify_committed_goldens(root: Path = ROOT) -> int:
    """Validate tests/golden/hf_fixtures.json and every JSON under tests/golden/logits/."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import fetch_hf_fixtures as fh

    hf_manifest = root / "tests" / "golden" / "hf_fixtures.json"
    if hf_manifest.is_file():
        fh.load_manifest(hf_manifest)

    logits_dir = root / "tests" / "golden" / "logits"
    count = 0
    if logits_dir.is_dir():
        for p in sorted(logits_dir.rglob("*.json")):
            if p.name == "prompts.json":
                continue
            doc = json.loads(p.read_text(encoding="utf-8"))
            validate_golden_doc(doc)
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Seppia independent golden logit generator & validator")
    ap.add_argument("--verify-committed", action="store_true", help="Validate committed golden JSONs & hf_fixtures.json")
    ap.add_argument("--build-tiny-gguf", choices=("muse_glimmer", "qwen35"), default=None)
    ap.add_argument("--family", choices=CANONICAL_FAMILIES, default=None)
    ap.add_argument("--oracle", choices=ALLOWED_ORACLES, default="pytorch_fp32")
    ap.add_argument("--model", default=None, help="Path to GGUF/checkpoint")
    ap.add_argument("--prompts", default=str(ROOT / "tests" / "golden" / "logits" / "prompts.json"))
    ap.add_argument("--decode-steps", type=int, default=8)
    ap.add_argument("--seppia-bin", default=str(ROOT / "build" / "sm89" / "seppia"))
    ap.add_argument("--out", default=None, help="Output path")
    args = ap.parse_args(argv)

    try:
        if args.verify_committed:
            n = verify_committed_goldens(ROOT)
            print(f"OK: verified {n} golden logit JSON file(s) and hf_fixtures.json")
            return 0

        if args.build_tiny_gguf:
            if not args.out:
                ap.error("--build-tiny-gguf requires --out")
            out_p = Path(args.out)
            if args.build_tiny_gguf == "muse_glimmer":
                build_tiny_muse_glimmer_gguf(out_p)
            else:
                build_tiny_qwen35_gguf(out_p)
            print(f"wrote {out_p} ({out_p.stat().st_size} bytes)")
            return 0

        if not args.model or not args.out:
            ap.error("requires --model and --out (or --verify-committed / --build-tiny-gguf)")
        out_p = Path(args.out)
        if args.oracle == "seppia_bf16_eager":
            run_seppia_bf16_eager_baseline(
                Path(args.seppia_bin),
                Path(args.model),
                Path(args.prompts),
                out_p,
                args.decode_steps,
                family=args.family,
            )
            return 0
        if args.oracle != "pytorch_fp32":
            raise ValueError(f"oracle {args.oracle!r} requires external runner integration; use pytorch_fp32 or seppia_bf16_eager")
        prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
        if args.family == "muse_glimmer":
            doc = run_pytorch_fp32_muse_glimmer(Path(args.model), prompts, decode_steps=args.decode_steps)
        elif args.family == "qwen35":
            doc = run_pytorch_fp32_qwen35(Path(args.model), prompts, decode_steps=args.decode_steps)
        else:
            raise ValueError(f"pytorch_fp32 tiny GGUF oracle supports muse_glimmer and qwen35, got {args.family!r}")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"wrote golden JSON ({len(doc['cases'])} cases) to {out_p}")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
