"""Independent inputs and worker evidence checks for the vision load matrix."""

from __future__ import annotations

import base64
import hashlib
import math
import re
import struct
import zlib
from enum import IntEnum
from typing import NamedTuple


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


# Reference encoder contracts, independent of the planner and server counts.
GRIDS = {
    "qwen4": Grid(32, 4096),
    "qwen35": Grid(32, 4096),
    "inkling2": Grid(40, 4096),
    "deepseek": Grid(42, 1024, 1, 2),
    "nemochonk": Grid(28, 3080, 1, side=1540, policy=Resize.MAX_SIDE),
    "muse_glimmer": Grid(28, 4096, policy=Resize.SMART),
}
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
