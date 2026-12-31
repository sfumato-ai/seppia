"""Independent inputs and worker evidence checks for the vision load matrix."""

from __future__ import annotations

import ast
import base64
import hashlib
import math
import operator
import re
import struct
import sys
import zlib
from enum import IntEnum
from pathlib import Path
from typing import Any, NamedTuple

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import gate_contract

REPO_ROOT = _SCRIPT_DIR.parent


class Resize(IntEnum):
    AREA = 0
    MAX_SIDE = 1
    SMART = 2


class Grid(NamedTuple):
    tile: int
    cap: int
    row_extra: int = 0
    image_extra: int = 0
    side: int = 0
    policy: Resize = Resize.AREA


_POLICY_MAP: dict[str, Resize] = {
    "area_u8": Resize.AREA,
    "area": Resize.AREA,
    "max_side_deferred_f32": Resize.MAX_SIDE,
    "max_side": Resize.MAX_SIDE,
    "smart_resize_deferred": Resize.SMART,
    "smart": Resize.SMART,
}

_CPP_INT_CONST_RE = re.compile(r"\binline\s+constexpr\s+int\s+(\w+)\s*=\s*(\d+)\s*;")
_CPP_INT_FIELD_RE = re.compile(r"\bint\s+(\w+)\s*=\s*([A-Za-z0-9_]+)\s*;")
_CPP_POLICY_RE = re.compile(r"ResizePolicy::(\w+)")


def grid_from_dict(spec: dict[str, Any]) -> Grid:
    """Build and validate a Grid from either Python Grid keys or C++ vision::GridSpec JSON keys."""
    if not isinstance(spec, dict):
        raise ValueError(f"grid spec must be a dict, got {type(spec).__name__}")
    tile = spec.get("tile", spec.get("tile_px"))
    cap = spec.get("cap", spec.get("max_tokens"))
    row_extra = spec.get("row_extra", spec.get("row_extra_tokens", 0))
    image_extra = spec.get("image_extra", spec.get("image_extra_tokens", 0))
    side = spec.get("side", spec.get("max_side_px", 0))
    raw_policy = spec.get("policy", spec.get("resize_policy", Resize.AREA))
    if isinstance(raw_policy, Resize):
        policy = raw_policy
    elif isinstance(raw_policy, int) and not isinstance(raw_policy, bool):
        try:
            policy = Resize(raw_policy)
        except ValueError as exc:
            raise ValueError(f"unknown resize policy {raw_policy!r}") from exc
    elif isinstance(raw_policy, str) and raw_policy.strip().lower() in _POLICY_MAP:
        policy = _POLICY_MAP[raw_policy.strip().lower()]
    else:
        raise ValueError(f"unknown resize policy {raw_policy!r}")
    for name, val, low in (("tile", tile, 1), ("cap", cap, 1), ("row_extra", row_extra, 0),
                           ("image_extra", image_extra, 0), ("side", side, 0)):
        if type(val) is not int or val < low:
            raise ValueError(f"invalid grid {name}: {val!r}")
    return Grid(tile=tile, cap=cap, row_extra=row_extra, image_extra=image_extra, side=side, policy=policy)


def _strip_comments(text: str) -> str:
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"/\*[\s\S]*?\*/", "", text)


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
}


def _eval_ast_int(node: ast.AST, env: dict[str, int], expr: str) -> int:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"unresolved C++ identifier {node.id!r} in {expr!r}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_ast_int(node.operand, env, expr)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_ast_int(node.left, env, expr), _eval_ast_int(node.right, env, expr))
    raise ValueError(f"unsupported integer expression {expr!r}")


def _eval_int_expr(expr: str, env: dict[str, int]) -> int:
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("empty integer expression")
    if "?" in cleaned and ":" in cleaned:
        cond, rest = cleaned.split("?", 1)
        then_s, else_s = rest.split(":", 1)
        if ">" in cond:
            lhs, rhs = cond.split(">", 1)
            return _eval_int_expr(then_s, env) if _eval_int_expr(lhs, env) > _eval_int_expr(rhs, env) else _eval_int_expr(else_s, env)
    cleaned = re.sub(r"\b[A-Za-z_]\w*\.", "", cleaned).replace("/", "//")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid integer expression {expr!r}") from exc
    return _eval_ast_int(tree.body, env, expr)


def _extract_braced(text: str, start_brace: int) -> str:
    depth = 0
    for idx in range(start_brace, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_brace + 1:idx]
    raise ValueError("unmatched brace in C++ vision header")


def _parse_default_grid_spec(repo_root: Path) -> Grid:
    vision_h = repo_root / "include" / "seppia" / "vision.h"
    if not vision_h.is_file():
        raise ValueError(f"missing vision header: {vision_h}")
    text = _strip_comments(vision_h.read_text(encoding="utf-8"))
    match = re.search(r"\bstruct\s+GridSpec\s*\{", text)
    if not match:
        raise ValueError(f"struct GridSpec not found in {vision_h}")
    body = _extract_braced(text, match.end() - 1)
    fields: dict[str, int] = {}
    for m in _CPP_INT_FIELD_RE.finditer(body):
        if m.group(2).isdigit():
            fields[m.group(1)] = int(m.group(2))
    policy_match = _CPP_POLICY_RE.search(body)
    policy = _POLICY_MAP[policy_match.group(1)] if policy_match else Resize.AREA
    return grid_from_dict({
        "tile_px": fields.get("tile_px"),
        "max_tokens": fields.get("max_tokens"),
        "row_extra_tokens": fields.get("row_extra_tokens", 0),
        "image_extra_tokens": fields.get("image_extra_tokens", 0),
        "max_side_px": fields.get("max_side_px", 0),
        "resize_policy": policy,
    })


def _parse_standard_27l_grid(repo_root: Path, defaults: Grid) -> Grid:
    cfg_h = repo_root / "src" / "vision" / "config.h"
    if not cfg_h.is_file():
        raise ValueError(f"missing vision config header: {cfg_h}")
    text = _strip_comments(cfg_h.read_text(encoding="utf-8"))
    match = re.search(r"\bstandard_27l\s*\([^)]*\)[^{]*\{", text)
    if not match:
        raise ValueError(f"Config::standard_27l not found in {cfg_h}")
    body = _extract_braced(text, match.end() - 1)
    patch_m = re.search(r"\bcfg\.patch_px\s*=\s*(\d+)\s*;", body)
    merge_m = re.search(r"\bcfg\.merge_size\s*=\s*(\d+)\s*;", body)
    tile_m = re.search(r"\.tile_px\s*=\s*(\d+)", body)
    if tile_m:
        tile = int(tile_m.group(1))
    elif patch_m and merge_m:
        tile = int(patch_m.group(1)) * int(merge_m.group(1))
    else:
        raise ValueError(f"unable to derive standard_27l tile_px from {cfg_h}")
    return defaults._replace(tile=tile)


def _parse_struct_ints(text: str, struct_name: str, env: dict[str, int]) -> dict[str, int]:
    match = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", text)
    if not match:
        return {}
    body = _extract_braced(text, match.end() - 1)
    out = dict(env)
    for m in _CPP_INT_FIELD_RE.finditer(body):
        name, rhs = m.group(1), m.group(2)
        if rhs.isdigit():
            out[name] = int(rhs)
        elif rhs in out:
            out[name] = out[rhs]
    return out


def _apply_grid_body(body: str, env: dict[str, int], defaults: Grid) -> Grid:
    local_env = dict(env)
    for m in re.finditer(r"\bconst\s+int\s+(\w+)\s*=\s*([^;]+);", body):
        local_env[m.group(1)] = _eval_int_expr(m.group(2), local_env)

    spec: dict[str, Any] = {
        "tile": defaults.tile,
        "cap": defaults.cap,
        "row_extra": defaults.row_extra,
        "image_extra": defaults.image_extra,
        "side": defaults.side,
        "policy": defaults.policy,
    }
    field_map = {
        "tile_px": "tile",
        "max_tokens": "cap",
        "row_extra_tokens": "row_extra",
        "image_extra_tokens": "image_extra",
        "max_side_px": "side",
    }
    for cpp_field, py_field in field_map.items():
        # Match either designated initializer `.field = expr` or assignment `gs.field = expr;`
        for pat in (
            rf"\.{cpp_field}\s*=\s*([^,}}\n;]+)",
            rf"\b\w+\.{cpp_field}\s*=\s*([^;]+);",
        ):
            m = re.search(pat, body)
            if m:
                spec[py_field] = _eval_int_expr(m.group(1), local_env)
                local_env[cpp_field] = spec[py_field]
                break
    policy_match = _CPP_POLICY_RE.search(body)
    if policy_match:
        spec["policy"] = _POLICY_MAP[policy_match.group(1)]
    return grid_from_dict(spec)


def _parse_family_grid(family: str, repo_root: Path, defaults: Grid, standard_27l: Grid) -> Grid:
    fam_dir = repo_root / "src" / "models" / family
    if not fam_dir.is_dir():
        raise ValueError(f"missing model family directory: {fam_dir}")
    sources: dict[str, str] = {}
    for rel in ("arch.h", "probe.h", "vision.h", f"{family}.cpp"):
        p = fam_dir / rel
        if p.is_file():
            sources[rel] = _strip_comments(p.read_text(encoding="utf-8"))
    combined_headers = "\n".join(sources.get(k, "") for k in ("arch.h", "probe.h", "vision.h"))
    env = {m.group(1): int(m.group(2)) for m in _CPP_INT_CONST_RE.finditer(combined_headers)}
    for struct_name in ("VisionConfig", "VisionArch"):
        env.update(_parse_struct_ints(combined_headers, struct_name, env))

    # 1. Dedicated constexpr `k_vision_grid{...}`
    m = re.search(r"\bk_vision_grid\s*\{", combined_headers)
    if m:
        return _apply_grid_body(_extract_braced(combined_headers, m.end() - 1), env, defaults)

    # 2. Dedicated `vision_grid_spec(...)` function
    m = re.search(r"\bvision_grid_spec\s*\([^)]*\)[^{]*\{", combined_headers)
    if m:
        return _apply_grid_body(_extract_braced(combined_headers, m.end() - 1), env, defaults)

    # 3. `info_.vision_grid = ...` in `<family>.cpp`
    fam_cpp = sources.get(f"{family}.cpp", "")
    if "standard_27l()" in fam_cpp:
        return standard_27l
    if "VisionArch::production().tile_px()" in fam_cpp:
        tile_m = re.search(r"\btile_px\s*\(\s*\)[^{]*\{\s*return\s+([^;]+);", combined_headers)
        if tile_m:
            return defaults._replace(tile=_eval_int_expr(tile_m.group(1), env))
    m = re.search(r"info_\.vision_grid\s*=\s*vision::GridSpec\s*\{", fam_cpp)
    if m:
        return _apply_grid_body(_extract_braced(fam_cpp, m.end() - 1), env, defaults)

    raise ValueError(f"could not determine vision::GridSpec for family {family!r} in {fam_dir}")


def load_grids(repo_root: Path | None = None) -> dict[str, Grid]:
    """Derive encoder Grid contracts dynamically from live C++ SSOT headers for all shipped families."""
    root = repo_root or REPO_ROOT
    families = gate_contract.parse_runtime_families(root / "CMakeLists.txt")
    defaults = _parse_default_grid_spec(root)
    standard_27l = _parse_standard_27l_grid(root, defaults)
    return {family: _parse_family_grid(family, root, defaults, standard_27l) for family in families}


GRIDS: dict[str, Grid] = load_grids()
RGB = {"red": b"\xff\0\0", "green": b"\0\xff\0", "blue": b"\0\0\xff", "yellow": b"\xff\xff\0"}


class Image(NamedTuple):
    w: int
    h: int
    color: str

    def part(self):
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

        header = struct.pack(">2I5B", self.w, self.h, 8, 2, 0, 0, 0)
        scanline = b"\0" + RGB[self.color] * self.w
        # Stream scanlines so even the pixel-limit rejection needs only a small fixture buffer.
        compressor = zlib.compressobj(level=1)
        data = b"".join(compressor.compress(scanline) for _ in range(self.h)) + compressor.flush()
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
               chunk(b"IDAT", data) + chunk(b"IEND", b""))
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                          "data": base64.b64encode(png).decode("ascii")}}


def _dims(grid, w, h):
    if grid.policy == Resize.SMART:
        cols, rows = (max(1, round(d / grid.tile)) for d in (w, h))
        if cols * rows > grid.cap:
            cols = max(1, math.isqrt(grid.cap * w // h))
            rows = max(1, math.isqrt(grid.cap * h // w))
    else:
        longest = max(w, h)
        if 0 < grid.side < longest:
            w, h = (max(1, round(d * grid.side / longest)) for d in (w, h))
        cols, rows = (math.ceil(d / grid.tile) for d in (w, h))
    return cols, rows, rows * (cols + grid.row_extra) + grid.image_extra


def expected(grid: Grid, image: Image, chunk: int) -> dict:
    """Search integer dimensions independently of the server's float scaling."""
    w, h, color = image
    cap = min(chunk, grid.cap) if grid.policy == Resize.AREA else grid.cap
    cols, rows, tokens = _dims(grid, w, h)
    if tokens > cap:
        longest, shortest = max(w, h), min(w, h)
        bound = math.isqrt((cap - grid.image_extra) * grid.tile**2 * longest // shortest)
        for side in range(min(longest, bound), 0, -1):
            other = max(1, (2 * side * shortest + longest) // (2 * longest))
            w, h = (side, other) if image.w >= image.h else (other, side)
            cols, rows, tokens = _dims(grid, w, h)
            if tokens <= cap:
                break
        else:
            raise ValueError(f"no valid grid for {image} at {cap} tokens")
    # ImageDigest hashes both axes, including orientation, and the final pixels.
    header = struct.pack("<9I", w, h, rows, cols, grid.tile, grid.row_extra, grid.image_extra,
                         grid.side, grid.policy)
    digest = hashlib.sha256(header)
    digest.update(RGB[color] * (w * h))
    return dict(width=w, height=h, cols=cols, rows=rows, tokens=tokens, digest=digest.hexdigest())


class Case(NamedTuple):
    images: tuple[Image, ...]
    text_tokens: int = 0
    prompt_tokens: int = 0
    reply_long: bool = False
    cancel: bool = False
    history: bool = False
    cache: bool = False


def matrix(chunk: int, clients: int):
    """Each tuple is one wave. History carries the actual answer and image prefix."""
    tiny = Image(40, 40, "red")
    large = Image(3840, 2160, "blue")
    yield (Case((tiny,), 500, cache=True),)
    yield (Case((tiny, large), 2048, history=True, cache=True),)
    yield (Case((tiny, large, Image(40, 40, "green")), 4096, history=True, cache=True),)
    for w, h, tokens in ((1920, 1080, 500), (2560, 1440, 2048), (3840, 2160, 16385),
                         (1919, 257, 2048), (257, 1919, 2048), (513, 517, 500)):
        yield (Case((Image(w, h, "blue"),), tokens),)
    # Exercise exact total lengths including the visual tokens and all wrappers.
    boundary = math.ceil(500 / chunk) * chunk
    for delta in (-1, 0, 1):
        yield (Case((tiny,), prompt_tokens=boundary + delta),)
    yield (Case((Image(1919, 257, "yellow"), Image(257, 1919, "green")), 2048),)
    odd = (513, 517)
    waves = (
        (500, [odd]),
        (2048, [odd, odd]),
        (500, [(40, 40), (1920, 1080), (2560, 1440), (3840, 2160)]),
        (500, [odd, odd]),
        (2048, [(1919, 257), (257, 1919), odd]),
        (8192, [odd, odd]),
    )
    for tokens, sizes in waves:
        if len(sizes) <= clients:
            yield tuple(Case((Image(w, h, color),), tokens, reply_long=True,
                             cancel=tokens == 8192 and i == 0)
                        for i, ((w, h), color) in enumerate(zip(sizes, RGB)))
    yield (Case((Image(40, 40, "blue"),), 500, cache=True),)
    yield (Case((tiny,), 500, cache=True),)


def validate_answer(case, answer, finish):
    colors = [img.color for img in case.images]
    words = re.findall(r"\w+", answer.lower())
    if words[:len(colors)] != colors:
        raise ValueError(f"wrong image order or color {answer!r}, expected {colors}")
    tail = words[len(colors):]
    if case.reply_long:
        expected_words = [str(n) for n in range(1, 201)]
        if (len(tail) < 8 or len(tail) > len(expected_words)
                or tail[:-1] != expected_words[:len(tail) - 1]
                or not expected_words[len(tail) - 1].startswith(tail[-1])
                or (finish == "stop" and tail != expected_words)):
            raise ValueError(f"invalid counted reply {answer!r}")
    elif tail:
        raise ValueError(f"unexpected extra answer {answer!r}")


def witness(rows, dispatches):
    """Only a successful decode covering every active slot proves overlap."""
    slots = sorted(r["slot"] for r in rows)
    if (not slots or min(slots) < 0 or len(set(slots)) != len(rows)
            or len({r["epoch"] for r in rows}) != len(rows)):
        raise ValueError("missing or duplicate worker slots or request epochs")
    active = sorted((r["slot"], r["epoch"]) for r in rows)
    low = max(r["begin_ns"] for r in rows)
    high = min(r["end_ns"] for r in rows)
    for d in dispatches:
        if (d["kind"] == "decode" and low <= d["start_ns"] < d["ns"] <= high
                and sorted(zip(d["slots"], d["epoch_ids"], strict=True)) == active):
            return d
    raise ValueError(f"no common decode dispatch for {slots} between {low} and {high}")


def worker_rows(events, chunk):
    """Join completed prompt chunks to engine returns using actual token IDs."""
    pending = {}
    rows = []
    for e in events:
        if e["kind"] == "decode":
            continue
        if e["kind"] == "prefill":
            pending.setdefault(e["key"], []).append(e)
            continue
        if e["kind"] != "finish" or e["key"] not in pending:
            raise ValueError(f"unmatched worker event {e}")
        parts = pending.pop(e["key"])
        first = parts[0]
        cursor = e["reused"]
        previous_ns = 0
        for p in parts:
            if (any(p[k] != first[k] for k in ("epoch", "slot", "images"))
                    or cursor != p["start"] or not 0 < p["end"] - cursor <= chunk
                    or not previous_ns < p["ns"] < e["ns"]):
                raise ValueError(f"invalid prefill continuity {p}")
            cursor = p["end"]
            previous_ns = p["ns"]
        if cursor != e["prompt"] or not 0 <= e["reused"] < cursor:
            raise ValueError(f"incomplete prefill {e}")
        pos = 0
        for start, tokens, _ in first["images"]:
            if start < pos or tokens < 1 or start + tokens > cursor:
                raise ValueError(f"invalid image interval {first}")
            pos = start + tokens
        rows.append(dict(e, epoch=first["epoch"], slot=first["slot"], images=first["images"],
                         first_ns=first["ns"], begin_ns=parts[-1]["ns"], end_ns=e["ns"]))
    if pending:
        raise ValueError("unfinished worker requests")
    return rows


def verify_wave(requests, events, chunk, initial_kv, require_growth=True):
    """Match the original request, worker slot, image IDs and response end to end."""
    rows = worker_rows(events, chunk)
    if len(rows) != len(requests) or len({r["id"] for r in requests}) != len(rows):
        raise ValueError("missing or duplicate requests")
    verified = []
    remaining = {row["id"]: row for row in rows}
    for req in requests:
        case = req["case"]
        wanted = [[im["tokens"], im["digest"]] for im in req["expected"]]
        row = remaining.pop(req["id"], None)
        if not row or [im[1:] for im in row["images"]] != wanted:
            raise ValueError(f"{req['id']} incorrect worker identity, image digest, order or grid")
        if row["prompt"] != req["target"] or not req["sent"] <= row["first_ns"]:
            raise ValueError(f"{req['id']} prompt length or worker interval mismatch")
        if not case.cache and row["reused"]:
            raise ValueError(f"{req['id']} unexpected reuse on a cold request")
        if case.history and row["reused"] < sum(row["images"][-2][:2]):
            raise ValueError(f"{req['id']} reuse did not include the previous image")
        if case.cancel:
            if (row["finish"] != "cancelled" or not 0 < row["generated"] < req["limit"]
                    or req["received"] > row["end_ns"] or not req["answer"].strip()):
                raise ValueError("stream did not cancel during active decoding")
            before, current = initial_kv["mapped_pages"], req["kv"]["mapped_pages"]
            if require_growth and not before < current <= initial_kv["reserved_pages"]:
                raise ValueError("no bounded KV growth before cancellation")
            if not require_growth and current != before:
                raise ValueError("fixed KV changed size before cancellation")
        else:
            if (req["received"] < row["end_ns"] or req["finish"] not in ("stop", "length")
                    or req["finish"] != row["finish"] or req["usage"]["prompt_tokens"] != row["prompt"]
                    or req["usage"]["completion_tokens"] != row["generated"]
                    or not 1 <= row["generated"] <= req["limit"]
                    or (row["finish"] == "length" and row["generated"] != req["limit"])):
                raise ValueError(f"{req['id']} worker and HTTP results disagree")
            validate_answer(case, req["answer"], req["finish"])
        verified.append(row)
    if len(rows) == 1 and not requests[0]["case"].reply_long:
        return verified, None  # One-word responses can terminate during prefill.
    dispatch = witness(verified, events)
    for req, row in zip(requests, verified, strict=True):
        if req["case"].cancel:
            if dispatch["ns"] >= req["received"]:
                raise ValueError("cancellation preceded the full-width dispatch")
            peers = [dict(p, begin_ns=max(p["begin_ns"], row["end_ns"])) for p in rows if p != row]
            witness(peers, events)
    return verified, dispatch


def check_identity(request, row, seen, prior_images):
    """Check cache identity for extensions, changed pixels and exact repeats."""
    key = request["body_sha256"]
    if request["case"].history:
        if prior_images != row["images"][:-1]:
            raise ValueError("history changed an image position or identity")
    elif key not in seen and row["reused"] > row["images"][0][0]:
        raise ValueError("reused a different image")
    if not request["case"].cancel:
        result = row["key"], row["images"], request["answer"]
        if seen.setdefault(key, result) != result:
            raise ValueError("repeat changed tokens, images or output")
