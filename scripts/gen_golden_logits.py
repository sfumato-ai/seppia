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
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gate_contract  # noqa: E402

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CANONICAL_FAMILIES: tuple[str, ...] = gate_contract.parse_runtime_families()

DYNAMIC_DIM_RUNTIME_FAMILIES: tuple[str, ...] = (
    "muse_glimmer",
    "qwen35",
    "qwen4",
    "nemochonk",
    "deepseek",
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
NEMOCHONK_CHAT_TEMPLATE = (
    "{% if false %}[AVAILABLE_TOOLS][TOOL_RESULTS]{% endif %}"
    "{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}"
)
DEEPSEEK_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "<｜User｜>{{ m.content }}"
    "{% endfor %}"
    "<｜Assistant｜>"
)
INKLING2_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "<|message_user|><|content_text|>{{ m.content }}<|end_message|>"
    "{% endfor %}"
    "<|message_model|><|content_text|>"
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
    if family in ("qwen35", "qwen4"):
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
    if family == "nemochonk":
        parts = [f"[INST]{m['content']}[/INST]" for m in messages]
        specials = {
            "<s>": 256,
            "</s>": 257,
            "[INST]": 258,
            "[/INST]": 259,
            "[MODEL_SETTINGS]": 260,
            "[/MODEL_SETTINGS]": 261,
            "[THINK]": 262,
            "[/THINK]": 263,
            "[TOOL_CALLS]": 264,
            "[ARGS]": 265,
            "[CALL_ID]": 266,
            "[IMG]": 267,
            "[AVAILABLE_TOOLS]": 268,
            "[TOOL_RESULTS]": 269,
        }
        return encode_byte_level_with_specials("".join(parts), specials)
    if family == "deepseek":
        parts = [f"<｜User｜>{m['content']}" for m in messages]
        parts.append("<｜Assistant｜>")
        specials = {
            "<｜begin▁of▁sentence｜>": 256,
            "<｜end▁of▁sentence｜>": 257,
            "<｜User｜>": 258,
            "<｜Assistant｜>": 259,
            "<think>": 260,
            "</think>": 261,
            "<｜image｜>": 262,
        }
        return encode_byte_level_with_specials("".join(parts), specials)
    if family == "inkling2":
        parts = [f"<|message_user|><|content_text|>{m['content']}<|end_message|>" for m in messages]
        parts.append("<|message_model|><|content_text|>")
        specials = {
            "<|message_model|>": 256,
            "<|message_user|>": 257,
            "<|message_system|>": 258,
            "<|message_tool|>": 259,
            "<|content_text|>": 260,
            "<|content_thinking|>": 261,
            "<|content_image|>": 262,
            "<|content_invoke_tool_json|>": 263,
            "<|content_invoke_tool_text|>": 264,
            "<|content_tool_error|>": 265,
            "<|end_message|>": 266,
            "<|content_model_end_sampling|>": 267,
            "<|endoftext|>": 268,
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

    def add_bool(self, key: str, val: bool) -> None:
        self._kvs.append((key, GGUF_TYPE_BOOL, b"\x01" if val else b"\x00"))

    def add_str_array(self, key: str, vals: list[str]) -> None:
        body = bytearray(struct.pack("<IQ", GGUF_TYPE_STRING, len(vals)))
        for s in vals:
            body.extend(self._pack_str(s))
        self._kvs.append((key, GGUF_TYPE_ARRAY, bytes(body)))

    def add_u32_array(self, key: str, vals: list[int]) -> None:
        body = struct.pack("<IQ", GGUF_TYPE_UINT32, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)
        self._kvs.append((key, GGUF_TYPE_ARRAY, body))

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


def build_tiny_qwen4_gguf(out_path: Path) -> Path:
    """Build deterministic 2-layer dynamic-dim hybrid HC+GDN+QSA+MoE qwen4 GGUF."""
    hidden = 256
    num_layers = 2
    full_interval = 2
    hc_count = 4
    hc_lowrank = 64
    hc_dim = hc_count * hidden
    q_heads = 4
    kv_heads = 2
    head_dim = 256
    rotary_dim = 64
    gdn_k_heads = 2
    gdn_v_heads = 4
    gdn_hd = 128
    gdn_conv_k = 4
    gdn_qkv_dim = (2 * gdn_k_heads + gdn_v_heads) * gdn_hd
    gdn_val_dim = gdn_v_heads * gdn_hd
    idx_q_heads = 4
    idx_kv_heads = 1
    idx_hd = 128
    idx_budget = 64
    idx_compress = 4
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
    w.add_str("general.architecture", "qwen4exp")
    w.add_str("general.name", "seppia-tiny-qwen4-2l-hc-gdn-qsa-moe")
    w.add_u32("qwen4exp.embedding_length", hidden)
    w.add_u32("qwen4exp.block_count", num_layers)
    w.add_u32("qwen4exp.context_length", 2048)
    w.add_u32("qwen4exp.attention.head_count", q_heads)
    w.add_u32("qwen4exp.attention.head_count_kv", kv_heads)
    w.add_u32("qwen4exp.attention.key_length", head_dim)
    w.add_u32("qwen4exp.expert_feed_forward_length", moe_inter)
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", sh_inter)
    w.add_u32("qwen4exp.expert_count", experts)
    w.add_u32("qwen4exp.expert_used_count", top_k)
    w.add_u32("qwen4exp.vocab_size", vocab)
    w.add_u32("qwen4exp.rope.dimension_count", rotary_dim)
    w.add_f32("qwen4exp.rope.freq_base", 10000000.0)
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_u32("qwen4exp.full_attention_interval", full_interval)
    w.add_u32("qwen4exp.hyper_connection.count", hc_count)
    w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lowrank)
    w.add_u32("qwen4exp.ssm.group_count", gdn_k_heads)
    w.add_u32("qwen4exp.ssm.time_step_rank", gdn_v_heads)
    w.add_u32("qwen4exp.ssm.state_size", gdn_hd)
    w.add_u32("qwen4exp.ssm.conv_kernel", gdn_conv_k)
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_q_heads)
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_hd)
    w.add_u32("qwen4exp.attention.indexer.top_k", idx_budget)
    w.add_u32_array("qwen4exp.attention.compress_ratios", [0, idx_compress])
    w.add_u32("qwen4exp.nextn_predict_layers", 0)
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str("tokenizer.ggml.pre", "qwen2")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", token_types)
    w.add_u32("tokenizer.ggml.eos_token_id", 257)
    w.add_str("tokenizer.chat_template", QWEN35_CHAT_TEMPLATE)

    w.add_tensor_bf16("token_embd.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.25, 101))
    w.add_tensor_bf16("output.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.20, 102))

    def _add_hc(pfx: str, salt: int, with_inject: bool) -> None:
        w.add_tensor_f32(pfx + "_norm.weight", (hc_dim,), [1.0 + 0.02 * ((i + salt) % 5) for i in range(hc_dim)])
        w.add_tensor_bf16(pfx + "_up.weight", (hc_dim, hc_lowrank), _det_weight_list(hc_dim * hc_lowrank, 0.08, salt + 1))
        w.add_tensor_bf16(pfx + "_down.weight", (hc_lowrank, hc_dim), _det_weight_list(hc_lowrank * hc_dim, 0.08, salt + 2))
        if with_inject:
            w.add_tensor_bf16(pfx + "_inject.weight", (hc_count, hc_dim), _det_weight_list(hc_count * hc_dim, 0.08, salt + 3))

    _add_hc("output_hc", 110, False)

    for l in range(num_layers):
        p = f"blk.{l}."
        s = 1000 * (l + 1)
        _add_hc(p + "hc_attn", s + 10, True)
        _add_hc(p + "hc_ffn", s + 20, True)
        is_full = ((l + 1) % full_interval) == 0
        if is_full:
            q_rows = q_heads * head_dim * 2
            kv_rows = kv_heads * head_dim
            w.add_tensor_bf16(p + "attn_q.weight", (q_rows, hidden), _det_weight_list(q_rows * hidden, 0.06, s + 31))
            w.add_tensor_bf16(p + "attn_k.weight", (kv_rows, hidden), _det_weight_list(kv_rows * hidden, 0.06, s + 32))
            w.add_tensor_bf16(p + "attn_v.weight", (kv_rows, hidden), _det_weight_list(kv_rows * hidden, 0.06, s + 33))
            w.add_tensor_bf16(p + "attn_output.weight", (hidden, q_heads * head_dim), _det_weight_list(hidden * q_heads * head_dim, 0.06, s + 34))
            w.add_tensor_f32(p + "attn_q_norm.weight", (head_dim,), [1.0 + 0.02 * (i % 5) for i in range(head_dim)])
            w.add_tensor_f32(p + "attn_k_norm.weight", (head_dim,), [1.0 + 0.02 * ((i + 2) % 5) for i in range(head_dim)])
            w.add_tensor_bf16(p + "indexer.q_proj.weight", (idx_q_heads * idx_hd, hidden), _det_weight_list(idx_q_heads * idx_hd * hidden, 0.06, s + 35))
            w.add_tensor_bf16(p + "indexer.k_proj.weight", (idx_kv_heads * idx_hd, hidden), _det_weight_list(idx_kv_heads * idx_hd * hidden, 0.06, s + 36))
            w.add_tensor_f32(p + "indexer.q_norm.weight", (idx_hd,), [1.0 + 0.01 * (i % 5) for i in range(idx_hd)])
            w.add_tensor_f32(p + "indexer.k_norm.weight", (idx_hd,), [1.0 + 0.01 * ((i + 1) % 5) for i in range(idx_hd)])
        else:
            w.add_tensor_bf16(p + "attn_qkv.weight", (gdn_qkv_dim, hidden), _det_weight_list(gdn_qkv_dim * hidden, 0.06, s + 41))
            w.add_tensor_bf16(p + "attn_gate.weight", (gdn_val_dim, hidden), _det_weight_list(gdn_val_dim * hidden, 0.06, s + 42))
            w.add_tensor_bf16(p + "ssm_beta.weight", (gdn_v_heads, hidden), _det_weight_list(gdn_v_heads * hidden, 0.10, s + 43))
            w.add_tensor_bf16(p + "ssm_alpha.weight", (gdn_v_heads, hidden), _det_weight_list(gdn_v_heads * hidden, 0.10, s + 44))
            w.add_tensor_f32(p + "ssm_conv1d.weight", (gdn_qkv_dim, gdn_conv_k), _det_weight_list(gdn_qkv_dim * gdn_conv_k, 0.15, s + 45))
            w.add_tensor_f32(p + "ssm_a", (gdn_v_heads,), [-0.45 - 0.1 * i for i in range(gdn_v_heads)])
            w.add_tensor_f32(p + "ssm_dt.bias", (gdn_v_heads,), [-0.2 + 0.05 * i for i in range(gdn_v_heads)])
            w.add_tensor_f32(p + "ssm_norm.weight", (gdn_hd,), [1.0 + 0.02 * (i % 4) for i in range(gdn_hd)])
            w.add_tensor_bf16(p + "ssm_out.weight", (hidden, gdn_val_dim), _det_weight_list(hidden * gdn_val_dim, 0.06, s + 46))

        w.add_tensor_bf16(p + "ffn_gate_inp.weight", (experts, hidden), _det_weight_list(experts * hidden, 0.80, s + 51))
        w.add_tensor_bf16(p + "ffn_gate_exps.weight", (experts, moe_inter, hidden), _det_weight_list(experts * moe_inter * hidden, 0.06, s + 52))
        w.add_tensor_bf16(p + "ffn_up_exps.weight", (experts, moe_inter, hidden), _det_weight_list(experts * moe_inter * hidden, 0.06, s + 53))
        w.add_tensor_bf16(p + "ffn_down_exps.weight", (experts, hidden, moe_inter), _det_weight_list(experts * hidden * moe_inter, 0.06, s + 54))
        w.add_tensor_bf16(p + "ffn_gate_shexp.weight", (sh_inter, hidden), _det_weight_list(sh_inter * hidden, 0.06, s + 55))
        w.add_tensor_bf16(p + "ffn_up_shexp.weight", (sh_inter, hidden), _det_weight_list(sh_inter * hidden, 0.06, s + 56))
        w.add_tensor_bf16(p + "ffn_down_shexp.weight", (hidden, sh_inter), _det_weight_list(hidden * sh_inter, 0.06, s + 57))
        w.add_tensor_bf16(p + "ffn_gate_inp_shexp.weight", (1, hidden), _det_weight_list(hidden, 0.15, s + 58))

    w.write(out_path)
    return out_path


def build_tiny_nemochonk_gguf(out_path: Path) -> Path:
    """Build deterministic 2-block dynamic-dim hybrid WideRes+GDP+DSA+LatentMoE nemochonk GGUF."""
    hidden = 256
    q_heads = 4
    kv_heads = 1
    head_dim = 256
    gdp_heads = 4
    gdp_qk = 128
    gdp_v = 64
    gdp_r = 3
    gdp_conv_k = 4
    gdp_ch = gdp_heads * (gdp_qk + gdp_r * (gdp_qk + gdp_v))
    idx_heads = 4
    idx_dim = 128
    idx_topk = 64
    dense_inter = 128
    moe_inter = 64
    moe_latent = 128
    experts = 8
    top_k = 2
    routed_scale = 3.16

    tokens = gpt2_byte_encoder() + [
        "<s>", "</s>", "[INST]", "[/INST]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]",
        "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "[IMG]",
        "[AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "<|u0|>", "<|u1|>",
    ]
    vocab = len(tokens)
    token_types = [1] * 256 + [3] * (vocab - 256)

    w = GgufWriter()
    w.add_str("general.architecture", "nemochonk")
    w.add_str("general.name", "seppia-tiny-nemochonk-2l-gdp-dsa-moe")
    w.add_u32("nemochonk.block_count", 2)
    w.add_u32("nemochonk.embedding_length", hidden)
    w.add_u32("nemochonk.context_length", 2048)
    w.add_u32("nemochonk.vocab_size", vocab)
    w.add_u32("nemochonk.attention.head_count", q_heads)
    w.add_u32_array("nemochonk.attention.head_count_kv", [0, kv_heads])
    w.add_u32("nemochonk.attention.key_length", head_dim)
    w.add_u32_array("nemochonk.feed_forward_length", [dense_inter, 0])
    w.add_u32_array("nemochonk.expert_feed_forward_length", [0, moe_inter])
    w.add_u32("nemochonk.expert_count", experts)
    w.add_u32("nemochonk.expert_used_count", top_k)
    w.add_u32("nemochonk.expert_shared_count", 1)
    w.add_u32("nemochonk.moe_latent_size", moe_latent)
    w.add_f32("nemochonk.expert_weights_scale", routed_scale)
    w.add_bool("nemochonk.expert_weights_norm", True)
    w.add_str("nemochonk.router_bias_space", "score")
    w.add_u32("nemochonk.hyper_connection.count", 3)
    w.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-5)
    w.add_u32("nemochonk.ssm.conv_kernel", gdp_conv_k)
    w.add_u32("nemochonk.ssm.group_count", gdp_heads)
    w.add_u32("nemochonk.ssm.state_size", gdp_qk)
    w.add_u32("nemochonk.ssm.time_step_rank", gdp_heads)
    w.add_u32("nemochonk.ssm.inner_size", gdp_heads * gdp_v)
    w.add_f32("nemochonk.ssm.decay_min", -2.0)
    w.add_u32("nemochonk.attention.indexer.head_count", idx_heads)
    w.add_u32("nemochonk.attention.indexer.key_length", idx_dim)
    w.add_u32("nemochonk.attention.indexer.top_k", idx_topk)
    w.add_u32("nemochonk.nextn_predict_layers", 0)
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", token_types)
    w.add_u32("tokenizer.ggml.bos_token_id", 256)
    w.add_u32("tokenizer.ggml.eos_token_id", 257)
    w.add_str("tokenizer.chat_template", NEMOCHONK_CHAT_TEMPLATE)

    w.add_tensor_bf16("token_embd.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.25, 201))
    w.add_tensor_f32("output_norm.weight", (hidden,), [1.0 + 0.03 * ((i % 5) - 2) for i in range(hidden)])
    w.add_tensor_f32("hc_head_read.weight", (3,), [0.35, 0.33, 0.32])
    w.add_tensor_bf16("output.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.20, 202))

    def _diag3(d0: float, d1: float, d2: float) -> list[float]:
        return [d0, 0.0, 0.0, 0.0, d1, 0.0, 0.0, 0.0, d2]

    # Block 0: GDP + Dense SqReLU-Tanh FFN
    p0 = "blk.0."
    w.add_tensor_f32(p0 + "hc_attn_read.weight", (3,), [0.40, 0.35, 0.25])
    w.add_tensor_f32(p0 + "hc_attn_write.weight", (3,), [0.55, 0.50, 0.45])
    w.add_tensor_f32(p0 + "hc_attn_mix.weight", (3, 3), _diag3(0.95, 0.94, 0.96))
    w.add_tensor_f32(p0 + "attn_norm.weight", (hidden,), [1.0 + 0.02 * (i % 5) for i in range(hidden)])
    w.add_tensor_bf16(p0 + "attn_q.weight", (gdp_heads * gdp_qk, hidden), _det_weight_list(gdp_heads * gdp_qk * hidden, 0.06, 211))
    w.add_tensor_bf16(p0 + "attn_k.weight", (gdp_r * gdp_heads * gdp_qk, hidden), _det_weight_list(gdp_r * gdp_heads * gdp_qk * hidden, 0.06, 212))
    w.add_tensor_bf16(p0 + "attn_v.weight", (gdp_r * gdp_heads * gdp_v, hidden), _det_weight_list(gdp_r * gdp_heads * gdp_v * hidden, 0.06, 213))
    w.add_tensor_bf16(p0 + "attn_gate.weight", (gdp_heads * gdp_v, hidden), _det_weight_list(gdp_heads * gdp_v * hidden, 0.06, 214))
    w.add_tensor_bf16(p0 + "ssm_alpha.weight", (gdp_heads, hidden), _det_weight_list(gdp_heads * hidden, 0.08, 215))
    w.add_tensor_bf16(p0 + "ssm_beta.weight", (gdp_r * gdp_heads, hidden), _det_weight_list(gdp_r * gdp_heads * hidden, 0.08, 216))
    w.add_tensor_bf16(p0 + "attn_output.weight", (hidden, gdp_heads * gdp_v), _det_weight_list(hidden * gdp_heads * gdp_v, 0.06, 217))
    w.add_tensor_f32(p0 + "ssm_conv1d.weight", (gdp_ch, gdp_conv_k), _det_weight_list(gdp_ch * gdp_conv_k, 0.15, 218))
    w.add_tensor_f32(p0 + "ssm_a.weight", (gdp_heads,), [-0.40 - 0.1 * i for i in range(gdp_heads)])
    w.add_tensor_f32(p0 + "ssm_dt.bias", (gdp_heads,), [-0.15 + 0.05 * i for i in range(gdp_heads)])
    w.add_tensor_f32(p0 + "ssm_norm.weight", (gdp_heads * gdp_v,), [1.0 + 0.02 * (i % 4) for i in range(gdp_heads * gdp_v)])
    w.add_tensor_f32(p0 + "hc_ffn_read.weight", (3,), [0.30, 0.40, 0.30])
    w.add_tensor_f32(p0 + "hc_ffn_write.weight", (3,), [0.45, 0.55, 0.50])
    w.add_tensor_f32(p0 + "hc_ffn_mix.weight", (3, 3), _diag3(0.96, 0.95, 0.94))
    w.add_tensor_f32(p0 + "ffn_norm.weight", (hidden,), [1.0 + 0.02 * ((i + 1) % 5) for i in range(hidden)])
    w.add_tensor_bf16(p0 + "ffn_up.weight", (dense_inter, hidden), _det_weight_list(dense_inter * hidden, 0.08, 221))
    w.add_tensor_bf16(p0 + "ffn_down.weight", (hidden, dense_inter), _det_weight_list(hidden * dense_inter, 0.08, 222))

    # Block 1: DSA (NoPE) + Shortcut Latent MoE
    p1 = "blk.1."
    w.add_tensor_f32(p1 + "hc_attn_read.weight", (3,), [0.35, 0.30, 0.35])
    w.add_tensor_f32(p1 + "hc_attn_write.weight", (3,), [0.50, 0.45, 0.55])
    w.add_tensor_f32(p1 + "hc_attn_mix.weight", (3, 3), _diag3(0.95, 0.96, 0.94))
    w.add_tensor_f32(p1 + "attn_norm.weight", (hidden,), [1.0 + 0.02 * ((i + 2) % 5) for i in range(hidden)])
    w.add_tensor_bf16(p1 + "attn_q.weight", (q_heads * head_dim, hidden), _det_weight_list(q_heads * head_dim * hidden, 0.06, 231))
    w.add_tensor_bf16(p1 + "attn_k.weight", (kv_heads * head_dim, hidden), _det_weight_list(kv_heads * head_dim * hidden, 0.06, 232))
    w.add_tensor_bf16(p1 + "attn_v.weight", (kv_heads * head_dim, hidden), _det_weight_list(kv_heads * head_dim * hidden, 0.06, 233))
    w.add_tensor_bf16(p1 + "attn_output.weight", (hidden, q_heads * head_dim), _det_weight_list(hidden * q_heads * head_dim, 0.06, 234))
    w.add_tensor_bf16(p1 + "indexer.attn_q_b.weight", (idx_heads * idx_dim, hidden), _det_weight_list(idx_heads * idx_dim * hidden, 0.06, 235))
    w.add_tensor_bf16(p1 + "indexer.attn_k.weight", (idx_dim, hidden), _det_weight_list(idx_dim * hidden, 0.06, 236))
    w.add_tensor_bf16(p1 + "indexer.proj.weight", (idx_heads, hidden), _det_weight_list(idx_heads * hidden, 0.06, 237))
    w.add_tensor_f32(p1 + "indexer.q_norm.weight", (hidden,), [1.0] * hidden)
    w.add_tensor_f32(p1 + "indexer.q_norm.bias", (hidden,), [0.0] * hidden)
    w.add_tensor_f32(p1 + "indexer.k_norm.weight", (idx_dim,), [1.0] * idx_dim)
    w.add_tensor_f32(p1 + "indexer.k_norm.bias", (idx_dim,), [0.0] * idx_dim)
    w.add_tensor_f32(p1 + "hc_ffn_read.weight", (3,), [0.33, 0.34, 0.33])
    w.add_tensor_f32(p1 + "hc_ffn_write.weight", (3,), [0.50, 0.50, 0.50])
    w.add_tensor_f32(p1 + "hc_ffn_mix.weight", (3, 3), _diag3(0.94, 0.95, 0.96))
    w.add_tensor_f32(p1 + "hc_moe_read.weight", (3,), [0.36, 0.32, 0.32])
    w.add_tensor_f32(p1 + "ffn_norm.weight", (hidden,), [1.0 + 0.02 * ((i + 3) % 5) for i in range(hidden)])
    w.add_tensor_f32(p1 + "ffn_pre_exp_norm.weight", (hidden,), [1.0 + 0.01 * ((i + 1) % 5) for i in range(hidden)])
    w.add_tensor_f32(p1 + "ffn_routed_norm.weight", (moe_latent,), [1.0 + 0.02 * (i % 4) for i in range(moe_latent)])
    w.add_tensor_bf16(p1 + "ffn_gate_inp.weight", (experts, hidden), _det_weight_list(experts * hidden, 0.75, 241))
    w.add_tensor_f32(p1 + "exp_probs_b.bias", (experts,), [0.02 * ((i % 4) - 1.5) for i in range(experts)])
    w.add_tensor_bf16(p1 + "ffn_latent_down.weight", (moe_latent, hidden), _det_weight_list(moe_latent * hidden, 0.08, 242))
    w.add_tensor_bf16(p1 + "ffn_latent_up.weight", (hidden, moe_latent), _det_weight_list(hidden * moe_latent, 0.08, 243))
    w.add_tensor_bf16(p1 + "ffn_up_shexp.weight", (moe_inter, hidden), _det_weight_list(moe_inter * hidden, 0.08, 244))
    w.add_tensor_bf16(p1 + "ffn_down_shexp.weight", (hidden, moe_inter), _det_weight_list(hidden * moe_inter, 0.08, 245))
    w.add_tensor_bf16(p1 + "ffn_up_exps.weight", (experts, moe_inter, moe_latent), _det_weight_list(experts * moe_inter * moe_latent, 0.08, 246))
    w.add_tensor_bf16(p1 + "ffn_down_exps.weight", (experts, moe_latent, moe_inter), _det_weight_list(experts * moe_latent * moe_inter, 0.08, 247))

    w.write(out_path)
    return out_path


def build_tiny_deepseek_gguf(out_path: Path) -> Path:
    """Build deterministic 2-layer dynamic-dim mHC+MLA+MoE deepseek GGUF."""
    hidden = 256
    num_layers = 2
    q_heads = 16
    head_dim = 512
    rotary_dim = 64
    q_lora = 128
    o_lora = 64
    o_groups = 4
    hc_count = 4
    hc_rows = 2 * hc_count + hc_count * hc_count
    experts = 8
    top_k = 2
    moe_inter = 128
    sh_inter = 128

    tokens = gpt2_byte_encoder() + [
        "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>",
        "<think>", "</think>", "<｜image｜>", "<|u0|>",
        "<|u1|>", "<|u2|>", "<|u3|>", "<|u4|>",
        "<|u5|>", "<|u6|>", "<|u7|>", "<|u8|>",
    ]
    vocab = len(tokens)
    token_types = [1] * 256 + [3] * (vocab - 256)

    w = GgufWriter()
    w.add_str("general.architecture", "deepseek41")
    w.add_str("general.name", "seppia-tiny-deepseek-2l-mhc-mla-moe")
    w.add_u32("deepseek41.embedding_length", hidden)
    w.add_u32("deepseek41.block_count", num_layers)
    w.add_u32("deepseek41.context_length", 2048)
    w.add_u32("deepseek41.vocab_size", vocab)
    w.add_u32("deepseek41.attention.head_count", q_heads)
    w.add_u32("deepseek41.attention.kv_lora_rank", head_dim)
    w.add_u32("deepseek41.attention.q_lora_rank", q_lora)
    w.add_u32("deepseek41.attention.output_lora_rank", o_lora)
    w.add_u32("deepseek41.attention.output_group_count", o_groups)
    w.add_u32("deepseek41.attention.sliding_window", 128)
    w.add_u32("deepseek41.rope.dimension_count", rotary_dim)
    w.add_f32("deepseek41.rope.freq_base", 10000.0)
    w.add_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_u32("deepseek41.expert_count", experts)
    w.add_u32("deepseek41.expert_used_count", top_k)
    w.add_u32("deepseek41.expert_feed_forward_length", moe_inter)
    w.add_u32("deepseek41.expert_shared_feed_forward_length", sh_inter)
    w.add_f32("deepseek41.expert_weights_scale", 1.5)
    w.add_f32("deepseek41.feed_forward_limit", 10.0)
    w.add_u32("deepseek41.hyper_connection.count", hc_count)
    w.add_u32("deepseek41.hyper_connection.sinkhorn_iterations", 20)
    w.add_f32("deepseek41.hyper_connection.epsilon", 1e-6)
    w.add_i32_array("deepseek41.attention.compress_ratios", [0, 0])
    w.add_i32_array("deepseek41.attention.kv_source_layers", [-1, -1])
    w.add_i32_array("deepseek41.attention.indexer.source_layers", [-1, -1])
    w.add_u32("deepseek41.nextn_predict_layers", 0)
    w.add_bool("clip.has_vision_encoder", False)
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", token_types)
    w.add_u32("tokenizer.ggml.bos_token_id", 256)
    w.add_u32("tokenizer.ggml.eos_token_id", 257)
    w.add_str("tokenizer.chat_template", DEEPSEEK_CHAT_TEMPLATE)

    w.add_tensor_bf16("token_embd.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.25, 301))
    w.add_tensor_f32("output_norm.weight", (hidden,), [1.0 + 0.03 * ((i % 5) - 2) for i in range(hidden)])
    w.add_tensor_bf16("output.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.20, 302))

    group_in = (q_heads * head_dim) // o_groups
    for l in range(num_layers):
        p = f"blk.{l}."
        s = 3000 * (l + 1)
        w.add_tensor_bf16(p + "hc_attn_fn.weight", (hc_rows, hc_count * hidden), _det_weight_list(hc_rows * hc_count * hidden, 0.02, s + 1))
        w.add_tensor_f32(p + "hc_attn_bias.weight", (hc_rows,), [0.05 * ((i % 5) - 2) for i in range(hc_rows)])
        w.add_tensor_f32(p + "hc_attn_scale.weight", (hc_rows,), [0.10] * hc_rows)
        w.add_tensor_bf16(p + "hc_ffn_fn.weight", (hc_rows, hc_count * hidden), _det_weight_list(hc_rows * hc_count * hidden, 0.02, s + 2))
        w.add_tensor_f32(p + "hc_ffn_bias.weight", (hc_rows,), [0.05 * (((i + 1) % 5) - 2) for i in range(hc_rows)])
        w.add_tensor_f32(p + "hc_ffn_scale.weight", (hc_rows,), [0.10] * hc_rows)
        w.add_tensor_f32(p + "attn_norm.weight", (hidden,), [1.0 + 0.02 * ((i + l) % 5) for i in range(hidden)])
        w.add_tensor_f32(p + "ffn_norm.weight", (hidden,), [1.0 + 0.02 * ((i + l + 1) % 5) for i in range(hidden)])
        w.add_tensor_bf16(p + "attn_q_a.weight", (q_lora, hidden), _det_weight_list(q_lora * hidden, 0.06, s + 11))
        w.add_tensor_f32(p + "attn_q_a_norm.weight", (q_lora,), [1.0 + 0.02 * (i % 5) for i in range(q_lora)])
        w.add_tensor_bf16(p + "attn_q_b.weight", (q_heads * head_dim, q_lora), _det_weight_list(q_heads * head_dim * q_lora, 0.04, s + 12))
        w.add_tensor_bf16(p + "attn_kv_a_mqa.weight", (head_dim, hidden), _det_weight_list(head_dim * hidden, 0.06, s + 13))
        w.add_tensor_f32(p + "attn_kv_a_norm.weight", (head_dim,), [1.0 + 0.02 * ((i + 2) % 5) for i in range(head_dim)])
        w.add_tensor_bf16(p + "attn_o_a.weight", (o_groups * o_lora, group_in), _det_weight_list(o_groups * o_lora * group_in, 0.04, s + 14))
        w.add_tensor_bf16(p + "attn_o_b.weight", (hidden, o_groups * o_lora), _det_weight_list(hidden * o_groups * o_lora, 0.06, s + 15))
        w.add_tensor_f32(p + "attn_sinks.weight", (q_heads,), [0.10 + 0.02 * (i % 4) for i in range(q_heads)])
        w.add_tensor_bf16(p + "ffn_gate_inp.weight", (experts, hidden), _det_weight_list(experts * hidden, 1.50, s + 21))
        w.add_tensor_f32(p + "exp_probs_b.bias", (experts,), [0.02 * ((i % 4) - 1.5) for i in range(experts)])
        w.add_tensor_bf16(p + "ffn_gate_shexp.weight", (sh_inter, hidden), _det_weight_list(sh_inter * hidden, 0.06, s + 22))
        w.add_tensor_bf16(p + "ffn_up_shexp.weight", (sh_inter, hidden), _det_weight_list(sh_inter * hidden, 0.06, s + 23))
        w.add_tensor_bf16(p + "ffn_down_shexp.weight", (hidden, sh_inter), _det_weight_list(hidden * sh_inter, 0.06, s + 24))
        w.add_tensor_bf16(p + "ffn_gate_exps.weight", (experts, moe_inter, hidden), _det_weight_list(experts * moe_inter * hidden, 0.06, s + 25))
        w.add_tensor_bf16(p + "ffn_up_exps.weight", (experts, moe_inter, hidden), _det_weight_list(experts * moe_inter * hidden, 0.06, s + 26))
        w.add_tensor_bf16(p + "ffn_down_exps.weight", (experts, hidden, moe_inter), _det_weight_list(experts * hidden * moe_inter, 0.06, s + 27))

    w.write(out_path)
    return out_path


def build_tiny_inkling2_gguf(out_path: Path) -> Path:
    """Build deterministic 2-layer dynamic-dim inkling2 GGUF (SWA + full attn, shortconv, softcap MoE)."""
    hidden = 256
    num_layers = 2
    q_heads = 4
    kv_heads = 2
    head_dim = 128
    kv_dim = kv_heads * head_dim
    d_rel = 16
    rel_extent = 64
    window = 32
    conv_k = 4
    inter = 128
    experts = 8
    top_k = 2

    tokens = gpt2_byte_encoder() + [
        "<|message_model|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>",
        "<|content_text|>", "<|content_thinking|>", "<|content_image|>", "<|content_invoke_tool_json|>",
        "<|content_invoke_tool_text|>", "<|content_tool_error|>", "<|end_message|>",
        "<|content_model_end_sampling|>", "<|endoftext|>", "<|u0|>", "<|u1|>", "<|u2|>",
    ]
    vocab = len(tokens)
    token_types = [1] * 256 + [3] * (vocab - 256)

    w = GgufWriter()
    w.add_str("general.architecture", "inkling2_loop")
    w.add_str("general.name", "seppia-tiny-inkling2-2l")
    w.add_u32("inkling2_loop.block_count", num_layers)
    w.add_u32("inkling2_loop.embedding_length", hidden)
    w.add_u32("inkling2_loop.context_length", 2048)
    w.add_u32("inkling2_loop.attention.head_count", q_heads)
    w.add_u32("inkling2_loop.attention.head_count_kv", kv_heads)
    w.add_u32("inkling2_loop.attention.key_length", head_dim)
    w.add_u32("inkling2_loop.attention.value_length", head_dim)
    w.add_u32("inkling2_loop.attention.relative_length", d_rel)
    w.add_u32("inkling2_loop.attention.relative_extent", rel_extent)
    w.add_u32("inkling2_loop.attention.sliding_window", window)
    w.add_u32("inkling2_loop.shortconv.l_cache", conv_k)
    w.add_u32("inkling2_loop.feed_forward_length", inter)
    w.add_u32("inkling2_loop.expert_feed_forward_length", inter)
    w.add_u32("inkling2_loop.expert_count", experts)
    w.add_u32("inkling2_loop.expert_used_count", top_k)
    w.add_u32("inkling2_loop.vocab_size", vocab)
    w.add_u32("inkling2_loop.vocab_size_unpadded", vocab)
    w.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_bool_array("inkling2_loop.attention.sliding_window_pattern", [True, False])
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", token_types)
    w.add_u32("tokenizer.ggml.eos_token_id", 268)
    w.add_str("tokenizer.chat_template", INKLING2_CHAT_TEMPLATE)

    w.add_tensor_bf16("token_embd.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.25, 401))
    w.add_tensor_f32("token_embd_norm.weight", (hidden,), [1.0 + 0.02 * (i % 5) for i in range(hidden)])
    w.add_tensor_f32("output_norm.weight", (hidden,), [1.0 + 0.03 * ((i % 5) - 2) for i in range(hidden)])
    w.add_tensor_bf16("output.weight", (vocab, hidden), _det_weight_list(vocab * hidden, 0.25, 402))

    for l in range(num_layers):
        p = f"blk.{l}."
        s = 4000 * (l + 1)
        is_full = (l == 1)
        if is_full:
            w.add_tensor_f32(p + "attn_q_inp_norm.weight", (hidden,), [1.0 + 0.02 * (i % 5) for i in range(hidden)])
            w.add_tensor_f32(p + "attn_k_inp_norm.weight", (hidden,), [1.0 + 0.02 * ((i + 1) % 5) for i in range(hidden)])
            w.add_tensor_f32(p + "attn_v_inp_norm.weight", (hidden,), [1.0 + 0.02 * ((i + 2) % 5) for i in range(hidden)])
            w.add_tensor_bf16(p + "attn_k_conv_proj.weight", (kv_heads * conv_k, hidden), _det_weight_list(kv_heads * conv_k * hidden, 0.05, s + 8))
            w.add_tensor_bf16(p + "attn_v_conv_proj.weight", (kv_heads * conv_k, hidden), _det_weight_list(kv_heads * conv_k * hidden, 0.05, s + 9))
            w.add_tensor_f32(p + "attn_k_conv.weight", (conv_k, kv_dim), _det_weight_list(conv_k * kv_dim, 0.15, s + 10))
            w.add_tensor_f32(p + "attn_v_conv.weight", (conv_k, kv_dim), _det_weight_list(conv_k * kv_dim, 0.15, s + 11))
        else:
            w.add_tensor_f32(p + "attn_norm.weight", (hidden,), [1.0 + 0.02 * (i % 5) for i in range(hidden)])
            w.add_tensor_f32(p + "attn_k_conv.weight", (kv_dim, conv_k), _det_weight_list(kv_dim * conv_k, 0.15, s + 10))
            w.add_tensor_f32(p + "attn_v_conv.weight", (kv_dim, conv_k), _det_weight_list(kv_dim * conv_k, 0.15, s + 11))

        w.add_tensor_bf16(p + "attn_q.weight", (q_heads * head_dim, hidden), _det_weight_list(q_heads * head_dim * hidden, 0.08, s + 1))
        w.add_tensor_bf16(p + "attn_gate.weight", (q_heads * head_dim, hidden), _det_weight_list(q_heads * head_dim * hidden, 0.08, s + 2))
        w.add_tensor_bf16(p + "attn_rel.weight", (q_heads * d_rel, hidden), _det_weight_list(q_heads * d_rel * hidden, 0.08, s + 3))
        w.add_tensor_bf16(p + "attn_sink_proj.weight", (q_heads, hidden), _det_weight_list(q_heads * hidden, 0.10, s + 4))
        w.add_tensor_bf16(p + "attn_k.weight", (kv_dim, hidden), _det_weight_list(kv_dim * hidden, 0.08, s + 5))
        w.add_tensor_bf16(p + "attn_v.weight", (kv_dim, hidden), _det_weight_list(kv_dim * hidden, 0.08, s + 6))
        w.add_tensor_bf16(p + "attn_output.weight", (hidden, q_heads * head_dim), _det_weight_list(hidden * q_heads * head_dim, 0.08, s + 7))
        w.add_tensor_f32(p + "attn_q_clip.weight", (q_heads * head_dim,), [1.0 + 0.02 * (i % 4) for i in range(q_heads * head_dim)])
        w.add_tensor_f32(p + "attn_rel_clip.weight", (q_heads * d_rel,), [1.0 + 0.02 * (i % 4) for i in range(q_heads * d_rel)])
        w.add_tensor_f32(p + "attn_rel_bias.weight", (d_rel, rel_extent), _det_weight_list(d_rel * rel_extent, 0.10, s + 12))
        w.add_tensor_f32(p + "attn_post_conv.weight", (hidden, conv_k), _det_weight_list(hidden * conv_k, 0.10, s + 13))
        w.add_tensor_f32(p + "ffn_norm.weight", (hidden,), [1.0 + 0.02 * ((i + 3) % 5) for i in range(hidden)])
        w.add_tensor_bf16(p + "ffn_gate_inp.weight", (experts, hidden), _det_weight_list(experts * hidden, 0.70, s + 21))
        w.add_tensor_f32(p + "exp_probs_b.bias", (experts,), [0.02 * ((i % 4) - 1.5) for i in range(experts)])
        w.add_tensor_bf16(p + "ffn_gate_exps.weight", (experts, inter, hidden), _det_weight_list(experts * inter * hidden, 0.08, s + 22))
        w.add_tensor_bf16(p + "ffn_up_exps.weight", (experts, inter, hidden), _det_weight_list(experts * inter * hidden, 0.08, s + 23))
        w.add_tensor_bf16(p + "ffn_down_exps.weight", (experts, hidden, inter), _det_weight_list(experts * hidden * inter, 0.08, s + 24))
        w.add_tensor_f32(p + "ffn_post_conv.weight", (hidden, conv_k), _det_weight_list(hidden * conv_k, 0.10, s + 25))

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


def _rope_offset_torch(
    x: Any, positions: Any, theta: float, rotary_dim: int, rope_offset: int, inverse: bool, torch_mod: Any
) -> Any:
    """Interleaved RoPE applied to slice [rope_offset : rope_offset + rotary_dim]."""
    half = rotary_dim // 2
    idx = torch_mod.arange(half, dtype=torch_mod.float32)
    freqs = theta ** (-2.0 * idx / float(rotary_dim))
    angles = positions.to(torch_mod.float32)[:, None] * freqs[None, :]
    cos = torch_mod.cos(angles)
    sin = torch_mod.sin(angles)
    if x.ndim == 3:
        cos = cos[:, None, :]
        sin = sin[:, None, :]
    out = x.clone()
    x0 = x[..., rope_offset : rope_offset + rotary_dim : 2]
    x1 = x[..., rope_offset + 1 : rope_offset + rotary_dim : 2]
    if inverse:
        out[..., rope_offset : rope_offset + rotary_dim : 2] = x0 * cos + x1 * sin
        out[..., rope_offset + 1 : rope_offset + rotary_dim : 2] = -x0 * sin + x1 * cos
    else:
        out[..., rope_offset : rope_offset + rotary_dim : 2] = x0 * cos - x1 * sin
        out[..., rope_offset + 1 : rope_offset + rotary_dim : 2] = x0 * sin + x1 * cos
    return out


def _sqrelu_tanh_torch(x: Any, clamp: float, torch_mod: Any) -> Any:
    pos = x > 0.0
    t = clamp * torch_mod.tanh(x / clamp) if clamp > 0.0 else x
    r = torch_mod.where(pos, torch_mod.clamp(t, min=0.0), torch_mod.zeros_like(x))
    return r * r


def run_pytorch_fp32_qwen4(
    gguf_path: Path,
    prompts: list[dict[str, Any]],
    decode_steps: int = 8,
    top_k: int = 16,
) -> dict[str, Any]:
    """Independent PyTorch FP32 reference forward pass for qwen4 HC+GDN+QSA+MoE GGUF."""
    import torch

    r = GgufReader(gguf_path)
    hidden = int(r.kv["qwen4exp.embedding_length"])
    num_layers = int(r.kv["qwen4exp.block_count"])
    full_iv = int(r.kv["qwen4exp.full_attention_interval"])
    hc_count = int(r.kv["qwen4exp.hyper_connection.count"])
    q_heads = int(r.kv["qwen4exp.attention.head_count"])
    kv_heads = int(r.kv["qwen4exp.attention.head_count_kv"])
    head_dim = int(r.kv["qwen4exp.attention.key_length"])
    rotary_dim = int(r.kv["qwen4exp.rope.dimension_count"])
    rope_theta = float(r.kv["qwen4exp.rope.freq_base"])
    rms_eps = float(r.kv["qwen4exp.attention.layer_norm_rms_epsilon"])
    gdn_kh = int(r.kv["qwen4exp.ssm.group_count"])
    gdn_vh = int(r.kv["qwen4exp.ssm.time_step_rank"])
    gdn_hd = int(r.kv["qwen4exp.ssm.state_size"])
    gdn_ck = int(r.kv["qwen4exp.ssm.conv_kernel"])
    moe_top_k = int(r.kv["qwen4exp.expert_used_count"])

    def _load_hc(pfx: str, with_inject: bool) -> dict[str, Any]:
        d = {
            "norm": _torch_tensor(r, pfx + "_norm.weight", torch),
            "up": _torch_tensor(r, pfx + "_up.weight", torch),
            "down": _torch_tensor(r, pfx + "_down.weight", torch),
        }
        if with_inject:
            d["inject"] = _torch_tensor(r, pfx + "_inject.weight", torch)
        return d

    embed = _torch_tensor(r, "token_embd.weight", torch)
    lm_head = _torch_tensor(r, "output.weight", torch)
    out_hc = _load_hc("output_hc", False)

    blocks = []
    for l in range(num_layers):
        p = f"blk.{l}."
        is_full = ((l + 1) % full_iv) == 0
        blk: dict[str, Any] = {
            "is_full": is_full,
            "hc_attn": _load_hc(p + "hc_attn", True),
            "hc_ffn": _load_hc(p + "hc_ffn", True),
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

    def _hc_mix(hc_state: Any, hc: dict[str, Any]) -> tuple[Any, Any | None]:
        T = hc_state.shape[0]
        nw = hc["norm"].reshape(hc_count, hidden)
        xn = _rms_norm_torch(hc_state, nw[None, :, :], rms_eps, torch)
        xn_flat = xn.reshape(T, hc_count * hidden)
        lo = torch.nn.functional.silu((xn_flat @ hc["down"].T) / float(hc_count))
        inj = None
        if "inject" in hc:
            inj = 2.0 * torch.sigmoid((xn_flat @ hc["inject"].T) / float(hc_count))
        gate = (lo @ hc["up"].T).reshape(T, hc_count, hidden)
        mixed = (xn * torch.sigmoid(gate)).sum(dim=1) / float(hc_count)
        return mixed, inj

    def forward_seq(tok_ids: list[int]) -> Any:
        t_idx = torch.tensor(tok_ids, dtype=torch.long)
        T = len(tok_ids)
        pos = torch.arange(T, dtype=torch.long)
        hc_state = embed[t_idx][:, None, :].repeat(1, hc_count, 1)
        scale = 1.0 / math.sqrt(float(head_dim))
        inv_sqrt_gd = 1.0 / math.sqrt(float(gdn_hd))
        key_dim = gdn_kh * gdn_hd

        for blk in blocks:
            x, inj_a = _hc_mix(hc_state, blk["hc_attn"])
            if blk["is_full"]:
                qg = (x @ blk["wq"].T).reshape(T, q_heads, 2 * head_dim)
                q = _rms_norm_torch(qg[..., :head_dim], blk["q_norm"], rms_eps, torch)
                gate = qg[..., head_dim:]
                k = _rms_norm_torch((x @ blk["wk"].T).reshape(T, kv_heads, head_dim), blk["k_norm"], rms_eps, torch)
                v = (x @ blk["wv"].T).reshape(T, kv_heads, head_dim)
                q = _rope_torch(q, pos, rope_theta, rotary_dim, False, torch)
                k = _rope_torch(k, pos, rope_theta, rotary_dim, False, torch)
                attn_out = _gqa_causal_attn_torch(q, k, v, gate, scale, None, torch) @ blk["wo"].T
            else:
                qkv_raw = x @ blk["qkv"].T
                z = (x @ blk["z"].T).reshape(T, gdn_vh, gdn_hd)
                b_proj = x @ blk["b"].T
                a_proj = x @ blk["a"].T
                pad_z = torch.zeros((gdn_ck - 1, qkv_raw.shape[1]), dtype=torch.float32)
                padded = torch.cat([pad_z, qkv_raw], dim=0)
                conv_out = torch.zeros_like(qkv_raw)
                for tap in range(gdn_ck):
                    conv_out = conv_out + padded[tap : tap + T, :] * blk["conv_w"][:, tap][None, :]
                conv_out = torch.nn.functional.silu(conv_out)
                q_all = conv_out[:, :key_dim].reshape(T, gdn_kh, gdn_hd)
                k_all = conv_out[:, key_dim : 2 * key_dim].reshape(T, gdn_kh, gdn_hd)
                v_all = conv_out[:, 2 * key_dim :].reshape(T, gdn_vh, gdn_hd)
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
                gated = _rms_norm_torch(gdn_out, blk["norm_w"], rms_eps, torch) * torch.sigmoid(z)
                attn_out = gated.reshape(T, gdn_vh * gdn_hd) @ blk["out"].T
            hc_state = hc_state + inj_a[:, :, None] * attn_out[:, None, :]

            x2, inj_m = _hc_mix(hc_state, blk["hc_ffn"])
            r_probs = torch.softmax(x2 @ blk["router_w"].T, dim=-1)
            top_w, top_i = torch.topk(r_probs, moe_top_k, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            moe_out = torch.zeros_like(x2)
            for t in range(T):
                xt = x2[t]
                for k_i in range(moe_top_k):
                    eid = int(top_i[t, k_i].item())
                    wt = top_w[t, k_i]
                    e_mid = torch.nn.functional.silu(xt @ blk["exp_g"][eid].T) * (xt @ blk["exp_u"][eid].T)
                    moe_out[t] = moe_out[t] + wt * (e_mid @ blk["exp_d"][eid].T)
            sh_mid = torch.nn.functional.silu(x2 @ blk["sh_g"].T) * (x2 @ blk["sh_u"].T)
            sh_out = sh_mid @ blk["sh_d"].T
            sh_gate = torch.sigmoid(x2 @ blk["sh_gate_inp"].T)
            mlp_tot = moe_out + sh_gate * sh_out
            hc_state = hc_state + inj_m[:, :, None] * mlp_tot[:, None, :]

        final_h, _ = _hc_mix(hc_state[-1:], out_hc)
        return (final_h @ lm_head.T)[0].tolist()

    return _collect_golden_cases("qwen4", gguf_path.stem, prompts, decode_steps, top_k, forward_seq)


def run_pytorch_fp32_nemochonk(
    gguf_path: Path,
    prompts: list[dict[str, Any]],
    decode_steps: int = 8,
    top_k: int = 16,
) -> dict[str, Any]:
    """Independent PyTorch FP32 reference forward pass for nemochonk WideRes+GDP+DSA+MoE GGUF."""
    import torch

    r = GgufReader(gguf_path)
    q_heads = int(r.kv["nemochonk.attention.head_count"])
    kv_heads_arr = list(r.kv["nemochonk.attention.head_count_kv"])
    kv_heads = next(int(x) for x in kv_heads_arr if int(x) > 0)
    head_dim = int(r.kv["nemochonk.attention.key_length"])
    rms_eps = float(r.kv["nemochonk.attention.layer_norm_rms_epsilon"])
    gdp_h = int(r.kv["nemochonk.ssm.group_count"])
    gdp_qk = int(r.kv["nemochonk.ssm.state_size"])
    gdp_v = int(r.kv["nemochonk.ssm.inner_size"]) // gdp_h
    gdp_ck = int(r.kv["nemochonk.ssm.conv_kernel"])
    gdp_r = 3
    decay_min = float(r.kv.get("nemochonk.ssm.decay_min", 0.0))
    moe_top_k = int(r.kv["nemochonk.expert_used_count"])
    routed_scale = float(r.kv["nemochonk.expert_weights_scale"])
    act_clamp = 16.0

    def _diag_t(name: str) -> Any:
        m = _torch_tensor(r, name, torch).reshape(3, 3)
        return torch.stack([m[0, 0], m[1, 1], m[2, 2]])

    embed = _torch_tensor(r, "token_embd.weight", torch)
    out_norm = _torch_tensor(r, "output_norm.weight", torch)
    hc_head_read = _torch_tensor(r, "hc_head_read.weight", torch)
    lm_head = _torch_tensor(r, "output.weight", torch)

    b0 = {
        "hc_a_r": _torch_tensor(r, "blk.0.hc_attn_read.weight", torch),
        "hc_a_w": _torch_tensor(r, "blk.0.hc_attn_write.weight", torch),
        "hc_a_m": _diag_t("blk.0.hc_attn_mix.weight"),
        "a_norm": _torch_tensor(r, "blk.0.attn_norm.weight", torch),
        "wq": _torch_tensor(r, "blk.0.attn_q.weight", torch),
        "wk": _torch_tensor(r, "blk.0.attn_k.weight", torch),
        "wv": _torch_tensor(r, "blk.0.attn_v.weight", torch),
        "wg": _torch_tensor(r, "blk.0.attn_gate.weight", torch),
        "wa": _torch_tensor(r, "blk.0.ssm_alpha.weight", torch),
        "wb": _torch_tensor(r, "blk.0.ssm_beta.weight", torch),
        "wo": _torch_tensor(r, "blk.0.attn_output.weight", torch),
        "conv_w": _torch_tensor(r, "blk.0.ssm_conv1d.weight", torch),
        "neg_exp_a": _torch_tensor(r, "blk.0.ssm_a.weight", torch),
        "dt_bias": _torch_tensor(r, "blk.0.ssm_dt.bias", torch),
        "o_norm": _torch_tensor(r, "blk.0.ssm_norm.weight", torch),
        "hc_f_r": _torch_tensor(r, "blk.0.hc_ffn_read.weight", torch),
        "hc_f_w": _torch_tensor(r, "blk.0.hc_ffn_write.weight", torch),
        "hc_f_m": _diag_t("blk.0.hc_ffn_mix.weight"),
        "f_norm": _torch_tensor(r, "blk.0.ffn_norm.weight", torch),
        "w1": _torch_tensor(r, "blk.0.ffn_up.weight", torch),
        "w2": _torch_tensor(r, "blk.0.ffn_down.weight", torch),
    }

    b1 = {
        "hc_a_r": _torch_tensor(r, "blk.1.hc_attn_read.weight", torch),
        "hc_a_w": _torch_tensor(r, "blk.1.hc_attn_write.weight", torch),
        "hc_a_m": _diag_t("blk.1.hc_attn_mix.weight"),
        "a_norm": _torch_tensor(r, "blk.1.attn_norm.weight", torch),
        "wq": _torch_tensor(r, "blk.1.attn_q.weight", torch),
        "wk": _torch_tensor(r, "blk.1.attn_k.weight", torch),
        "wv": _torch_tensor(r, "blk.1.attn_v.weight", torch),
        "wo": _torch_tensor(r, "blk.1.attn_output.weight", torch),
        "hc_f_r": _torch_tensor(r, "blk.1.hc_ffn_read.weight", torch),
        "hc_f_w": _torch_tensor(r, "blk.1.hc_ffn_write.weight", torch),
        "hc_f_m": _diag_t("blk.1.hc_ffn_mix.weight"),
        "hc_m_r": _torch_tensor(r, "blk.1.hc_moe_read.weight", torch),
        "f_norm": _torch_tensor(r, "blk.1.ffn_norm.weight", torch),
        "pre_exp_norm": _torch_tensor(r, "blk.1.ffn_pre_exp_norm.weight", torch),
        "routed_norm": _torch_tensor(r, "blk.1.ffn_routed_norm.weight", torch),
        "router_w": _torch_tensor(r, "blk.1.ffn_gate_inp.weight", torch),
        "router_b": _torch_tensor(r, "blk.1.exp_probs_b.bias", torch),
        "lat_down": _torch_tensor(r, "blk.1.ffn_latent_down.weight", torch),
        "lat_up": _torch_tensor(r, "blk.1.ffn_latent_up.weight", torch),
        "sh_w1": _torch_tensor(r, "blk.1.ffn_up_shexp.weight", torch),
        "sh_w2": _torch_tensor(r, "blk.1.ffn_down_shexp.weight", torch),
        "exp_w1": _torch_tensor(r, "blk.1.ffn_up_exps.weight", torch),
        "exp_w2": _torch_tensor(r, "blk.1.ffn_down_exps.weight", torch),
    }

    def _wr_read(streams: Any, r3: Any, norm_w: Any) -> Any:
        mixed = (streams * r3[None, :, None]).sum(dim=1)
        return _rms_norm_torch(mixed, norm_w, rms_eps, torch)

    def _wr_write(streams: Any, m3: Any, w3: Any, upd: Any) -> Any:
        return streams * m3[None, :, None] + upd[:, None, :] * w3[None, :, None]

    def forward_seq(tok_ids: list[int]) -> Any:
        t_idx = torch.tensor(tok_ids, dtype=torch.long)
        T = len(tok_ids)
        streams = embed[t_idx][:, None, :].repeat(1, 3, 1)

        # Block 0: GDP + Dense SqReLU-Tanh FFN
        x0 = _wr_read(streams, b0["hc_a_r"], b0["a_norm"])
        q_raw = x0 @ b0["wq"].T
        k_raw = x0 @ b0["wk"].T
        v_raw = x0 @ b0["wv"].T
        z0 = (x0 @ b0["wg"].T).reshape(T, gdp_h, gdp_v)
        a_proj = x0 @ b0["wa"].T
        b_proj = x0 @ b0["wb"].T
        qkv_raw = torch.cat([q_raw, k_raw, v_raw], dim=-1)
        pad_z = torch.zeros((gdp_ck - 1, qkv_raw.shape[1]), dtype=torch.float32)
        padded = torch.cat([pad_z, qkv_raw], dim=0)
        conv_out = torch.zeros_like(qkv_raw)
        for tap in range(gdp_ck):
            conv_out = conv_out + padded[tap : tap + T, :] * b0["conv_w"][:, tap][None, :]
        conv_out = torch.nn.functional.silu(conv_out)
        q_dim = gdp_h * gdp_qk
        k_dim = gdp_r * gdp_h * gdp_qk
        q_c = conv_out[:, :q_dim].reshape(T, gdp_h, gdp_qk)
        k_c = conv_out[:, q_dim : q_dim + k_dim].reshape(T, gdp_r, gdp_h, gdp_qk)
        v_c = conv_out[:, q_dim + k_dim :].reshape(T, gdp_r, gdp_h, gdp_v)
        q_scale = 1.0 / math.sqrt(float(gdp_qk))
        rec = torch.zeros((gdp_h, gdp_v, gdp_qk), dtype=torch.float32)
        gdp_out = torch.zeros((T, gdp_h, gdp_v), dtype=torch.float32)
        for t in range(T):
            for hi in range(gdp_h):
                g_val = b0["neg_exp_a"][hi] * torch.nn.functional.softplus(a_proj[t, hi] + b0["dt_bias"][hi])
                if decay_min < 0.0:
                    g_val = torch.clamp(g_val, min=decay_min, max=0.0)
                rec[hi] = rec[hi] * torch.exp(g_val)
                for j in range(gdp_r):
                    kv = k_c[t, j, hi]
                    kh = kv * torch.rsqrt((kv * kv).sum() + 1e-6)
                    beta = torch.sigmoid(b_proj[t, j * gdp_h + hi])
                    vv = v_c[t, j, hi]
                    p = rec[hi] @ kh
                    rec[hi] = rec[hi] + torch.outer(beta * (vv - p), kh)
                qv = q_c[t, hi]
                qh = qv * torch.rsqrt((qv * qv).sum() + 1e-6) * q_scale
                gdp_out[t, hi] = rec[hi] @ qh
        u0 = gdp_out * torch.nn.functional.silu(z0)
        onw = b0["o_norm"].reshape(gdp_h, gdp_v)
        y0 = _rms_norm_torch(u0, onw[None, :, :], rms_eps, torch).reshape(T, gdp_h * gdp_v)
        mixer0 = y0 @ b0["wo"].T
        streams = _wr_write(streams, b0["hc_a_m"], b0["hc_a_w"], mixer0)

        xf0 = _wr_read(streams, b0["hc_f_r"], b0["f_norm"])
        ffn0 = _sqrelu_tanh_torch(xf0 @ b0["w1"].T, act_clamp, torch) @ b0["w2"].T
        streams = _wr_write(streams, b0["hc_f_m"], b0["hc_f_w"], ffn0)

        # Block 1: DSA (NoPE) + Shortcut Latent MoE
        x1 = _wr_read(streams, b1["hc_a_r"], b1["a_norm"])
        x_routed = _wr_read(streams, b1["hc_m_r"], b1["pre_exp_norm"])
        q1 = (x1 @ b1["wq"].T).reshape(T, q_heads, head_dim)
        k1 = (x1 @ b1["wk"].T).reshape(T, kv_heads, head_dim)
        v1 = (x1 @ b1["wv"].T).reshape(T, kv_heads, head_dim)
        dsa_attn = _gqa_causal_attn_torch(q1, k1, v1, None, 1.0 / math.sqrt(float(head_dim)), None, torch)
        mixer1 = dsa_attn @ b1["wo"].T
        streams = _wr_write(streams, b1["hc_a_m"], b1["hc_a_w"], mixer1)

        x_shared = _wr_read(streams, b1["hc_f_r"], b1["f_norm"])
        sh_out = _sqrelu_tanh_torch(x_shared @ b1["sh_w1"].T, act_clamp, torch) @ b1["sh_w2"].T
        r_logits = x_routed @ b1["router_w"].T
        r_sig = torch.sigmoid(r_logits)
        r_sel = r_sig + b1["router_b"][None, :]
        _, top_i = torch.topk(r_sel, moe_top_k, dim=-1)
        top_s = torch.gather(r_sig, 1, top_i)
        top_w = top_s * (routed_scale / (top_s.sum(dim=-1, keepdim=True) + 1e-20))
        x_lat = x_routed @ b1["lat_down"].T
        lat_out = torch.zeros_like(x_lat)
        for t in range(T):
            xl = x_lat[t]
            for k_i in range(moe_top_k):
                eid = int(top_i[t, k_i].item())
                wt = top_w[t, k_i]
                eh = _sqrelu_tanh_torch(xl @ b1["exp_w1"][eid].T, act_clamp, torch)
                lat_out[t] = lat_out[t] + wt * (eh @ b1["exp_w2"][eid].T)
        routed_out = _rms_norm_torch(lat_out, b1["routed_norm"], rms_eps, torch) @ b1["lat_up"].T
        streams = _wr_write(streams, b1["hc_f_m"], b1["hc_f_w"], sh_out + routed_out)

        final_h = _wr_read(streams[-1:], hc_head_read, out_norm)
        return (final_h @ lm_head.T)[0].tolist()

    return _collect_golden_cases("nemochonk", gguf_path.stem, prompts, decode_steps, top_k, forward_seq)


def run_pytorch_fp32_deepseek(
    gguf_path: Path,
    prompts: list[dict[str, Any]],
    decode_steps: int = 8,
    top_k: int = 16,
) -> dict[str, Any]:
    """Independent PyTorch FP32 reference forward pass for deepseek mHC+MLA+MoE GGUF."""
    import torch

    r = GgufReader(gguf_path)
    hidden = int(r.kv["deepseek41.embedding_length"])
    num_layers = int(r.kv["deepseek41.block_count"])
    q_heads = int(r.kv["deepseek41.attention.head_count"])
    head_dim = int(r.kv["deepseek41.attention.kv_lora_rank"])
    o_lora = int(r.kv["deepseek41.attention.output_lora_rank"])
    o_groups = int(r.kv["deepseek41.attention.output_group_count"])
    window = int(r.kv["deepseek41.attention.sliding_window"])
    rotary_dim = int(r.kv["deepseek41.rope.dimension_count"])
    rope_theta = float(r.kv["deepseek41.rope.freq_base"])
    rms_eps = float(r.kv["deepseek41.attention.layer_norm_rms_epsilon"])
    moe_top_k = int(r.kv["deepseek41.expert_used_count"])
    routed_scale = float(r.kv["deepseek41.expert_weights_scale"])
    swiglu_limit = float(r.kv["deepseek41.feed_forward_limit"])
    hc_count = int(r.kv["deepseek41.hyper_connection.count"])
    sinkhorn_iters = int(r.kv["deepseek41.hyper_connection.sinkhorn_iterations"])
    hc_eps = float(r.kv["deepseek41.hyper_connection.epsilon"])

    embed = _torch_tensor(r, "token_embd.weight", torch)
    out_norm = _torch_tensor(r, "output_norm.weight", torch)
    lm_head = _torch_tensor(r, "output.weight", torch)

    blocks = []
    for l in range(num_layers):
        p = f"blk.{l}."
        blocks.append({
            "hc_a_fn": _torch_tensor(r, p + "hc_attn_fn.weight", torch),
            "hc_a_b": _torch_tensor(r, p + "hc_attn_bias.weight", torch),
            "hc_a_s": _torch_tensor(r, p + "hc_attn_scale.weight", torch),
            "hc_f_fn": _torch_tensor(r, p + "hc_ffn_fn.weight", torch),
            "hc_f_b": _torch_tensor(r, p + "hc_ffn_bias.weight", torch),
            "hc_f_s": _torch_tensor(r, p + "hc_ffn_scale.weight", torch),
            "in_norm": _torch_tensor(r, p + "attn_norm.weight", torch),
            "post_norm": _torch_tensor(r, p + "ffn_norm.weight", torch),
            "wq_a": _torch_tensor(r, p + "attn_q_a.weight", torch),
            "q_norm": _torch_tensor(r, p + "attn_q_a_norm.weight", torch),
            "wq_b": _torch_tensor(r, p + "attn_q_b.weight", torch),
            "wkv_a": _torch_tensor(r, p + "attn_kv_a_mqa.weight", torch),
            "kv_norm": _torch_tensor(r, p + "attn_kv_a_norm.weight", torch),
            "wo_a": _torch_tensor(r, p + "attn_o_a.weight", torch),
            "wo_b": _torch_tensor(r, p + "attn_o_b.weight", torch),
            "sink": _torch_tensor(r, p + "attn_sinks.weight", torch),
            "router_w": _torch_tensor(r, p + "ffn_gate_inp.weight", torch),
            "router_b": _torch_tensor(r, p + "exp_probs_b.bias", torch),
            "sh_g": _torch_tensor(r, p + "ffn_gate_shexp.weight", torch),
            "sh_u": _torch_tensor(r, p + "ffn_up_shexp.weight", torch),
            "sh_d": _torch_tensor(r, p + "ffn_down_shexp.weight", torch),
            "exp_g": _torch_tensor(r, p + "ffn_gate_exps.weight", torch),
            "exp_u": _torch_tensor(r, p + "ffn_up_exps.weight", torch),
            "exp_d": _torch_tensor(r, p + "ffn_down_exps.weight", torch),
        })

    def _mhc_mixes(x: Any, fn: Any, alpha: Any, bias: Any) -> tuple[Any, Any, Any]:
        T = x.shape[0]
        x_flat = x.reshape(T, hc_count * hidden)
        rsqrt_rms = torch.rsqrt(x_flat.pow(2).mean(dim=-1, keepdim=True) + 1e-20)
        proj = (x_flat @ fn.T) * rsqrt_rms * alpha[None, :] + bias[None, :]
        nxt_pre = torch.sigmoid(proj[:, :hc_count]) + hc_eps
        post = 2.0 * torch.sigmoid(proj[:, hc_count : 2 * hc_count])
        m = proj[:, 2 * hc_count :].reshape(T, hc_count, hc_count)
        m = torch.softmax(m, dim=-1) + hc_eps
        m = m / (m.sum(dim=1, keepdim=True) + hc_eps)
        for _ in range(1, sinkhorn_iters):
            m = m / (m.sum(dim=-1, keepdim=True) + hc_eps)
            m = m / (m.sum(dim=1, keepdim=True) + hc_eps)
        return nxt_pre, post, m

    def _mhc_collapse(x: Any, pre: Any) -> Any:
        return (x * pre[:, :, None]).sum(dim=1)

    def _mhc_expand(sub: Any, res: Any, post: Any, comb: Any) -> Any:
        return torch.einsum("trc,trd->tcd", comb, res) + post[:, :, None] * sub[:, None, :]

    def forward_seq(tok_ids: list[int]) -> Any:
        t_idx = torch.tensor(tok_ids, dtype=torch.long)
        T = len(tok_ids)
        pos = torch.arange(T, dtype=torch.long)
        x_cur = embed[t_idx][:, None, :].repeat(1, hc_count, 1)
        cur_pre = torch.zeros((T, hc_count), dtype=torch.float32)
        cur_pre[:, 0] = 1.0
        scale = 1.0 / math.sqrt(float(head_dim))
        rope_off = head_dim - rotary_dim
        group_in = (q_heads * head_dim) // o_groups
        rows_idx = torch.arange(T)[:, None]
        cols_idx = torch.arange(T)[None, :]
        causal_mask = (cols_idx > rows_idx) | ((rows_idx - cols_idx) >= window)

        for blk in blocks:
            nxt_pre, post_m, comb_m = _mhc_mixes(x_cur, blk["hc_a_fn"], blk["hc_a_s"], blk["hc_a_b"])
            sub_in = _mhc_collapse(x_cur, cur_pre)
            norm_in = _rms_norm_torch(sub_in, blk["in_norm"], rms_eps, torch)

            q_low = _rms_norm_torch(norm_in @ blk["wq_a"].T, blk["q_norm"], rms_eps, torch)
            q = (q_low @ blk["wq_b"].T).reshape(T, q_heads, head_dim)
            kv = _rms_norm_torch(norm_in @ blk["wkv_a"].T, blk["kv_norm"], rms_eps, torch)
            q = _rope_offset_torch(q, pos, rope_theta, rotary_dim, rope_off, False, torch)
            kv = _rope_offset_torch(kv, pos, rope_theta, rotary_dim, rope_off, False, torch)

            scores = torch.einsum("thd,sd->hts", q, kv) * scale
            scores = scores.masked_fill(causal_mask[None, :, :], float("-inf"))
            sink_col = blk["sink"][:, None, None].expand(q_heads, T, 1)
            probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
            o_attn = torch.einsum("hts,sd->thd", probs, kv)
            o_attn = _rope_offset_torch(o_attn, pos, rope_theta, rotary_dim, rope_off, True, torch)
            o_grp = torch.einsum(
                "tgi,goi->tgo",
                o_attn.reshape(T, o_groups, group_in),
                blk["wo_a"].reshape(o_groups, o_lora, group_in),
            ).reshape(T, o_groups * o_lora)
            attn_out = o_grp @ blk["wo_b"].T
            x_nxt = _mhc_expand(attn_out, x_cur, post_m, comb_m)

            cur_pre, post_f, comb_f = _mhc_mixes(x_nxt, blk["hc_f_fn"], blk["hc_f_s"], blk["hc_f_b"])
            sub_in2 = _mhc_collapse(x_nxt, nxt_pre)
            norm_in2 = _rms_norm_torch(sub_in2, blk["post_norm"], rms_eps, torch)

            r_logits = norm_in2 @ blk["router_w"].T
            r_s = torch.sqrt(torch.clamp(torch.nn.functional.softplus(r_logits), min=0.0))
            _, top_i = torch.topk(r_s + blk["router_b"][None, :], moe_top_k, dim=-1)
            top_s = torch.gather(r_s, 1, top_i)
            top_w = top_s * (routed_scale / (top_s.sum(dim=-1, keepdim=True) + 1e-20))
            moe_out = torch.zeros_like(norm_in2)
            for t in range(T):
                xt = norm_in2[t]
                for k_i in range(moe_top_k):
                    eid = int(top_i[t, k_i].item())
                    wt = top_w[t, k_i]
                    g_val = torch.clamp(xt @ blk["exp_g"][eid].T, max=swiglu_limit)
                    u_val = torch.clamp(xt @ blk["exp_u"][eid].T, min=-swiglu_limit, max=swiglu_limit)
                    e_mid = torch.nn.functional.silu(g_val) * u_val
                    moe_out[t] = moe_out[t] + wt * (e_mid @ blk["exp_d"][eid].T)
            sh_mid = torch.nn.functional.silu(norm_in2 @ blk["sh_g"].T) * (norm_in2 @ blk["sh_u"].T)
            sh_out = sh_mid @ blk["sh_d"].T
            x_cur = _mhc_expand(moe_out + sh_out, x_nxt, post_f, comb_f)

        final_in = _mhc_collapse(x_cur[-1:], cur_pre[-1:])
        y = _rms_norm_torch(final_in, out_norm, rms_eps, torch)
        return (y @ lm_head.T)[0].tolist()

    return _collect_golden_cases("deepseek", gguf_path.stem, prompts, decode_steps, top_k, forward_seq)


def run_pytorch_fp32_inkling2(
    gguf_path: Path,
    prompts: list[dict[str, Any]],
    decode_steps: int = 8,
    top_k: int = 16,
) -> dict[str, Any]:
    """Independent PyTorch FP32 reference forward pass for inkling2 GGUF."""
    import torch

    r = GgufReader(gguf_path)
    num_layers = int(r.kv["inkling2_loop.block_count"])
    q_heads = int(r.kv["inkling2_loop.attention.head_count"])
    kv_heads = int(r.kv["inkling2_loop.attention.head_count_kv"])
    head_dim = int(r.kv["inkling2_loop.attention.key_length"])
    d_rel = int(r.kv["inkling2_loop.attention.relative_length"])
    rel_extent = int(r.kv["inkling2_loop.attention.relative_extent"])
    window = int(r.kv["inkling2_loop.attention.sliding_window"])
    conv_k = int(r.kv["inkling2_loop.shortconv.l_cache"])
    moe_top_k = int(r.kv["inkling2_loop.expert_used_count"])
    rms_eps = float(r.kv["inkling2_loop.attention.layer_norm_rms_epsilon"])
    swa_pat = list(r.kv["inkling2_loop.attention.sliding_window_pattern"])
    logit_softcap = 30.0

    embed = _torch_tensor(r, "token_embd.weight", torch)
    embed_norm = _torch_tensor(r, "token_embd_norm.weight", torch)
    out_norm = _torch_tensor(r, "output_norm.weight", torch)
    lm_head = _torch_tensor(r, "output.weight", torch)

    blocks = []
    for l in range(num_layers):
        p = f"blk.{l}."
        is_full = not bool(swa_pat[l])
        blk: dict[str, Any] = {
            "is_full": is_full,
            "wq": _torch_tensor(r, p + "attn_q.weight", torch),
            "wg": _torch_tensor(r, p + "attn_gate.weight", torch),
            "wr": _torch_tensor(r, p + "attn_rel.weight", torch),
            "wsink": _torch_tensor(r, p + "attn_sink_proj.weight", torch),
            "wk": _torch_tensor(r, p + "attn_k.weight", torch),
            "wv": _torch_tensor(r, p + "attn_v.weight", torch),
            "wo": _torch_tensor(r, p + "attn_output.weight", torch),
            "q_clip": _torch_tensor(r, p + "attn_q_clip.weight", torch),
            "r_clip": _torch_tensor(r, p + "attn_rel_clip.weight", torch),
            "rel_proj": _torch_tensor(r, p + "attn_rel_bias.weight", torch),
            "k_conv": _torch_tensor(r, p + "attn_k_conv.weight", torch),
            "v_conv": _torch_tensor(r, p + "attn_v_conv.weight", torch),
            "attn_post_conv": _torch_tensor(r, p + "attn_post_conv.weight", torch),
            "ffn_norm": _torch_tensor(r, p + "ffn_norm.weight", torch),
            "router_w": _torch_tensor(r, p + "ffn_gate_inp.weight", torch),
            "router_b": _torch_tensor(r, p + "exp_probs_b.bias", torch),
            "exp_g": _torch_tensor(r, p + "ffn_gate_exps.weight", torch),
            "exp_u": _torch_tensor(r, p + "ffn_up_exps.weight", torch),
            "exp_d": _torch_tensor(r, p + "ffn_down_exps.weight", torch),
            "ffn_post_conv": _torch_tensor(r, p + "ffn_post_conv.weight", torch),
        }
        if is_full:
            blk.update({
                "q_in_norm": _torch_tensor(r, p + "attn_q_inp_norm.weight", torch),
                "k_in_norm": _torch_tensor(r, p + "attn_k_inp_norm.weight", torch),
                "v_in_norm": _torch_tensor(r, p + "attn_v_inp_norm.weight", torch),
                "wk_dyn": _torch_tensor(r, p + "attn_k_conv_proj.weight", torch),
                "wv_dyn": _torch_tensor(r, p + "attn_v_conv_proj.weight", torch),
            })
        else:
            blk["attn_norm"] = _torch_tensor(r, p + "attn_norm.weight", torch)
        blocks.append(blk)

    def _l2_clip(v: Any, limit: float) -> Any:
        norm = torch.sqrt(v.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        return v * torch.clamp(limit / norm, max=1.0)

    def _causal_depthwise_conv(x: Any, w_ck: Any) -> Any:
        T, C = x.shape
        padded = torch.cat([torch.zeros((conv_k - 1, C), dtype=torch.float32), x], dim=0)
        acc = torch.zeros_like(x)
        for tap in range(conv_k):
            acc = acc + padded[tap : tap + T, :] * w_ck[:, tap][None, :]
        return acc

    def forward_seq(tok_ids: list[int]) -> Any:
        t_idx = torch.tensor(tok_ids, dtype=torch.long)
        T = len(tok_ids)
        h = _rms_norm_torch(embed[t_idx], embed_norm, rms_eps, torch)
        q_scale = 1.0 / math.sqrt(float(head_dim))
        inv_sqrt5 = 1.0 / math.sqrt(5.0)
        inv_3 = 1.0 / 3.0
        gqa = q_heads // kv_heads
        rows_idx = torch.arange(T)[:, None]
        cols_idx = torch.arange(T)[None, :]
        dist = torch.clamp(rows_idx - cols_idx, min=0, max=rel_extent - 1)
        tau = (1.0 + 0.1 * torch.log1p(torch.arange(T, dtype=torch.float32)))[:, None, None]

        for blk in blocks:
            if blk["is_full"]:
                xq = _rms_norm_torch(h, blk["q_in_norm"], rms_eps, torch)
                xk = _rms_norm_torch(h, blk["k_in_norm"], rms_eps, torch)
                xv = _rms_norm_torch(h, blk["v_in_norm"], rms_eps, torch)
            else:
                xq = xk = xv = _rms_norm_torch(h, blk["attn_norm"], rms_eps, torch)

            q = ((xq @ blk["wq"].T) * blk["q_clip"][None, :]).reshape(T, q_heads, head_dim)
            q = _l2_clip(q, 16.0)
            rel = ((xq @ blk["wr"].T) * blk["r_clip"][None, :]).reshape(T, q_heads, d_rel)
            rel = _l2_clip(rel, 16.0)
            if blk["is_full"]:
                q = q * tau
                rel = rel * tau
            gate = (xq @ blk["wg"].T).reshape(T, q_heads, head_dim)
            sink = (xq @ blk["wsink"].T).transpose(0, 1)

            k_raw = xk @ blk["wk"].T
            v_raw = xv @ blk["wv"].T
            if blk["is_full"]:
                k_dyn = (xk @ blk["wk_dyn"].T).reshape(T, kv_heads, conv_k)
                v_dyn = (xv @ blk["wv_dyn"].T).reshape(T, kv_heads, conv_k)
                pad_k = torch.cat([torch.zeros((conv_k - 1, k_raw.shape[1]), dtype=torch.float32), k_raw], dim=0)
                pad_v = torch.cat([torch.zeros((conv_k - 1, v_raw.shape[1]), dtype=torch.float32), v_raw], dim=0)
                kc_acc = torch.zeros_like(k_raw)
                vc_acc = torch.zeros_like(v_raw)
                for lag in range(conv_k):
                    sw_k = blk["k_conv"][lag][None, :] + k_dyn[:, :, lag].repeat_interleave(head_dim, dim=1)
                    sw_v = blk["v_conv"][lag][None, :] + v_dyn[:, :, lag].repeat_interleave(head_dim, dim=1)
                    kc_acc = kc_acc + sw_k * pad_k[conv_k - 1 - lag : conv_k - 1 - lag + T]
                    vc_acc = vc_acc + sw_v * pad_v[conv_k - 1 - lag : conv_k - 1 - lag + T]
                k_c = (kc_acc + k_raw) * inv_3
                v_c = (vc_acc + v_raw) * inv_3
            else:
                k_c = (_causal_depthwise_conv(k_raw, blk["k_conv"]) + k_raw) * inv_sqrt5
                v_c = (_causal_depthwise_conv(v_raw, blk["v_conv"]) + v_raw) * inv_sqrt5

            k = _l2_clip(k_c.reshape(T, kv_heads, head_dim), 16.0)
            v = _rms_norm_torch(v_c.reshape(T, kv_heads, head_dim), None, 1e-6, torch)
            k_rep = k.repeat_interleave(gqa, dim=1)
            v_rep = v.repeat_interleave(gqa, dim=1)

            rel_bias_full = torch.einsum("thr,re->hte", rel, blk["rel_proj"])
            rel_scores = rel_bias_full[:, rows_idx, dist]
            scores = torch.einsum("thd,shd->hts", q, k_rep) * q_scale + rel_scores
            mask = cols_idx > rows_idx
            if not blk["is_full"]:
                mask = mask | ((rows_idx - cols_idx) >= window)
            scores = scores.masked_fill(mask[None, :, :], float("-inf"))
            probs = torch.softmax(torch.cat([scores, sink[:, :, None]], dim=-1), dim=-1)[..., :-1]
            ao = torch.einsum("hts,shd->thd", probs, v_rep) * torch.sigmoid(gate)
            ao_proj = ao.reshape(T, q_heads * head_dim) @ blk["wo"].T
            h = h + (_causal_depthwise_conv(ao_proj, blk["attn_post_conv"]) + ao_proj) * inv_sqrt5

            xm = _rms_norm_torch(h, blk["ffn_norm"], rms_eps, torch)
            r_sig = torch.sigmoid(xm @ blk["router_w"].T)
            _, top_i = torch.topk(r_sig + blk["router_b"][None, :], moe_top_k, dim=-1)
            top_s = torch.gather(r_sig, 1, top_i)
            top_w = top_s * (float(moe_top_k) / (top_s.sum(dim=-1, keepdim=True) + 1e-20))
            moe_out = torch.zeros_like(xm)
            for t in range(T):
                xt = xm[t]
                for k_i in range(moe_top_k):
                    eid = int(top_i[t, k_i].item())
                    wt = top_w[t, k_i]
                    gv = xt @ blk["exp_g"][eid].T
                    uv = xt @ blk["exp_u"][eid].T
                    e_mid = (4.0 * torch.tanh(gv * 0.25) * torch.sigmoid(gv)) * (25.0 * torch.tanh(uv * 0.04))
                    moe_out[t] = moe_out[t] + wt * (e_mid @ blk["exp_d"][eid].T)
            h = h + (_causal_depthwise_conv(moe_out, blk["ffn_post_conv"]) + moe_out) * inv_sqrt5

        y = _rms_norm_torch(h[-1:], out_norm, rms_eps, torch)
        logits = (y @ lm_head.T)[0]
        logits = logit_softcap * torch.tanh(logits / logit_softcap)
        return logits.tolist()

    return _collect_golden_cases("inkling2", gguf_path.stem, prompts, decode_steps, top_k, forward_seq)


TINY_GGUF_BUILDERS: dict[str, Any] = {
    "muse_glimmer": build_tiny_muse_glimmer_gguf,
    "qwen35": build_tiny_qwen35_gguf,
    "qwen4": build_tiny_qwen4_gguf,
    "nemochonk": build_tiny_nemochonk_gguf,
    "deepseek": build_tiny_deepseek_gguf,
    "inkling2": build_tiny_inkling2_gguf,
}

PYTORCH_FP32_RUNNERS: dict[str, Any] = {
    "muse_glimmer": run_pytorch_fp32_muse_glimmer,
    "qwen35": run_pytorch_fp32_qwen35,
    "qwen4": run_pytorch_fp32_qwen4,
    "nemochonk": run_pytorch_fp32_nemochonk,
    "deepseek": run_pytorch_fp32_deepseek,
    "inkling2": run_pytorch_fp32_inkling2,
}


def build_tiny_gguf(family: str, out_path: Path) -> Path:
    if family not in TINY_GGUF_BUILDERS:
        raise ValueError(f"unsupported tiny GGUF family: {family!r}")
    return TINY_GGUF_BUILDERS[family](out_path)


def run_pytorch_fp32(
    family: str,
    gguf_path: Path,
    prompts: list[dict[str, Any]],
    decode_steps: int = 8,
    top_k: int = 16,
) -> dict[str, Any]:
    if family not in PYTORCH_FP32_RUNNERS:
        raise ValueError(f"unsupported pytorch_fp32 family: {family!r}")
    return PYTORCH_FP32_RUNNERS[family](gguf_path, prompts, decode_steps=decode_steps, top_k=top_k)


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
        "min_top1_agreement": 0.9,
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
    ap.add_argument("--build-tiny-gguf", choices=CANONICAL_FAMILIES, default=None)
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
            build_tiny_gguf(args.build_tiny_gguf, out_p)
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
        if not args.family:
            ap.error("--oracle pytorch_fp32 requires --family")
        prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
        doc = run_pytorch_fp32(args.family, Path(args.model), prompts, decode_steps=args.decode_steps)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"wrote golden JSON ({len(doc['cases'])} cases) to {out_p}")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
