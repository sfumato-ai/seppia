#!/usr/bin/env python3
"""Check real allocation, mapping, transfer and release calls on Linux CUDA builds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import gate_contract

REPO_ROOT = _SCRIPT_DIR.parent

_INT_CONST_RE = re.compile(r"\binline\s+constexpr\s+int\s+(\w+)\s*=\s*(\d+)\s*;")
_SHIFT_CONST_RE = re.compile(
    r"\bconstexpr\s+std::size_t\s+(\w+)\s*=\s*std::size_t\{(\d+)\}\s*<<\s*(\d+)\s*;"
)


@dataclass(frozen=True)
class StateGeometry:
    """State allocation geometry parsed dynamically from live C++ architecture headers."""

    visits: int
    sliding_visits: int
    kv_heads: int
    head_dim: int
    hidden: int
    window: int
    conv_k: int
    page_tokens: int
    max_slots: int = 2
    checkpoint_slots: int = 1

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def full_visits(self) -> int:
        return self.visits - self.sliding_visits

    @property
    def total_slots(self) -> int:
        return self.max_slots + self.checkpoint_slots


def parse_inkling2_state_geometry(repo_root: Path | None = None) -> StateGeometry:
    root = repo_root or REPO_ROOT
    arch_path = root / "src" / "models" / "inkling2" / "arch.h"
    if not arch_path.is_file():
        raise ValueError(f"missing arch header: {arch_path}")
    text = arch_path.read_text(encoding="utf-8")
    consts = {m.group(1): int(m.group(2)) for m in _INT_CONST_RE.finditer(text)}
    required = (
        "k_visits",
        "k_sliding_visits",
        "k_kv_heads",
        "k_head_dim",
        "k_hidden",
        "k_window",
        "k_conv_k",
        "k_page_tokens",
    )
    missing = [name for name in required if name not in consts]
    if missing:
        raise ValueError(f"missing constants {missing} in {arch_path}")
    geom = StateGeometry(
        visits=consts["k_visits"],
        sliding_visits=consts["k_sliding_visits"],
        kv_heads=consts["k_kv_heads"],
        head_dim=consts["k_head_dim"],
        hidden=consts["k_hidden"],
        window=consts["k_window"],
        conv_k=consts["k_conv_k"],
        page_tokens=consts["k_page_tokens"],
    )
    if (geom.visits <= 0 or geom.sliding_visits < 0 or geom.sliding_visits >= geom.visits
            or geom.kv_heads <= 0 or geom.head_dim <= 0 or geom.hidden <= 0
            or geom.window <= 0 or geom.conv_k <= 1 or geom.page_tokens <= 0):
        raise ValueError(f"invalid parsed StateGeometry: {geom}")
    return geom


def parse_fallback_slab_bytes(repo_root: Path | None = None) -> int:
    root = repo_root or REPO_ROOT
    heap_path = root / "src" / "cuda" / "heap.cpp"
    if not heap_path.is_file():
        raise ValueError(f"missing heap source: {heap_path}")
    text = heap_path.read_text(encoding="utf-8")
    for match in _SHIFT_CONST_RE.finditer(text):
        if match.group(1) == "k_fallback_slab_bytes":
            value = int(match.group(2)) << int(match.group(3))
            if value > 0:
                return value
    raise ValueError(f"k_fallback_slab_bytes not found in {heap_path}")


def default_other_family_count(repo_root: Path | None = None) -> int:
    root = repo_root or REPO_ROOT
    families = gate_contract.parse_runtime_families(root / "CMakeLists.txt")
    if len(families) < 2:
        raise ValueError(f"expected >= 2 runtime families in CMakeLists.txt, got {families}")
    return len(families) - 1


def read_events(text: str) -> list[tuple[str, tuple[int, ...]]]:
    events = []
    for line in text.splitlines():
        if line.startswith("trace "):
            _, name, *fields = line.split()
            values = tuple(map(int, fields))
            if any(not 0 <= value < 2**64 for value in values):
                raise ValueError(f"invalid field at event {len(events) + 1}")
            events.append((name, values))
    return events


def round_up(size: int, alignment: int) -> int:
    return -(-size // alignment) * alignment


class Trace:
    def __init__(
        self,
        events: list[tuple[str, tuple[int, ...]]],
        *,
        state_geom: StateGeometry | None = None,
        other_family_count: int | None = None,
        fallback_slab_bytes: int | None = None,
        repo_root: Path | None = None,
    ):
        self.events = events
        self.index = 0
        self.live: dict[str, dict[int, tuple[int, int, int]]] = {}
        self.peaks: dict[str, dict] = {}
        self.granule = 0
        self.stream = 0
        self.state_geom = state_geom or parse_inkling2_state_geometry(repo_root)
        self.other_family_count = (
            other_family_count if other_family_count is not None else default_other_family_count(repo_root)
        )
        if self.other_family_count < 0:
            raise ValueError(f"invalid other_family_count {self.other_family_count}")
        self.fallback_slab_bytes = (
            fallback_slab_bytes if fallback_slab_bytes is not None else parse_fallback_slab_bytes(repo_root)
        )
        if self.fallback_slab_bytes <= 0:
            raise ValueError(f"invalid fallback_slab_bytes {self.fallback_slab_bytes}")

    def expect(self, name: str, *fields: int | None) -> tuple[int, ...]:
        expected = fields if name in {"begin", "end"} else (0, *fields)
        if self.index == len(self.events):
            raise ValueError(f"missing {name} at event {self.index + 1}")
        actual, values = self.events[self.index]
        self.index += 1
        if actual != name or len(values) != len(expected) or not all(
            got == want if want is not None else got != 0 for want, got in zip(expected, values)
        ):
            raise ValueError(
                f"event {self.index} expected {name} {expected}, observed {actual} {values}"
            )
        return values[1:]

    def acquire(self, kind: str, identity: int, size: int):
        end = identity + (1 if kind == "handles" else size)
        shared = ("reservations", "buffers", "anonymous", "mapped_host", "file")
        for key in shared if kind in shared else (kind,):
            for start, (old_end, _, _) in self.live.get(key, {}).items():
                if identity < old_end and start < end:
                    raise ValueError(f"overlapping {key} and {kind} at event {self.index}")
        if end > 2**64:
            raise ValueError(f"overflowing {kind} at event {self.index}")
        self.live.setdefault(kind, {})[identity] = (end, size, self.index)
        groups = {
            "device": ("handles", "buffers"),
            "host": ("anonymous", "mapped_host"),
            "pinned": ("pins", "mapped_host"),
            "virtual": ("reservations",),
            "file_map": ("file",),
        }
        for group, kinds in groups.items():
            if kind not in kinds:
                continue
            active = [entry for key in kinds for entry in self.live.get(key, {}).values()]
            total = sum(size for _, size, _ in active)
            if total > self.peaks.get(group, {}).get("bytes", 0):
                self.peaks[group] = {
                    "bytes": total, "event": self.index,
                    "backing_events": sorted(event for _, _, event in active),
                }

    def release(self, kind: str, identity: int):
        if self.live.get(kind, {}).pop(identity, None) is None:
            raise ValueError(f"released missing {kind} at event {self.index}")

    def reserve(self, size: int) -> int:
        base = self.expect("reserve", None, size, 0, 0, 0)[0]
        if base % self.granule:
            raise ValueError(f"misaligned VA at event {self.index}")
        self.acquire("reservations", base, size)
        return base

    def bind_range(self, specs: list[tuple[int, int, int | None]]):
        if not specs:
            raise ValueError(f"empty bind_range at event {self.index}")
        start = specs[0][0]
        total = 0
        chunks = []
        for address, size, handle in specs:
            if address != start + total:
                raise ValueError(f"discontiguous bind_range at event {self.index}")
            if handle is None:
                handle = self.expect("create", None, size, 1, 1, 0, 0)[0]
                self.acquire("handles", handle, size)
            self.expect("map", address, size, 0, handle, 0)
            chunks.append((address, size, handle))
            total += size
        self.expect("access", start, total, 1, 1, 0, 3)
        return chunks

    def bind(self, address: int, size: int, handle: int | None = None):
        return self.bind_range([(address, size, handle)])[0]

    def drop(self, chunks):
        self.expect("drain")
        for address, size, handle in reversed(chunks):
            self.expect("unmap", address, size)
            self.expect("release", handle)
            self.release("handles", handle)

    def close(self, base: int, size: int, chunks):
        self.drop(chunks)
        self.expect("unreserve", base, size)
        self.release("reservations", base)

    def fill(self, ptr: int, value: int, size: int):
        self.expect("fill", ptr, value, size, self.stream)

    def check_state(self):
        granule = self.granule
        g = self.state_geom
        width = g.kv_dim
        conv_hist = g.conv_k - 1
        ring = g.sliding_visits * g.window * width * 2
        position = g.sliding_visits * g.window * 8
        kv = g.visits * conv_hist * width * 4
        conv = g.visits * conv_hist * g.hidden * 4
        rows = [ring, ring, position, kv, kv, conv, conv]
        slots = g.total_slots
        reserved = round_up(slots * sum(rows), granule)
        base = self.reserve(reserved)
        fixed = []
        mapped = 0
        offsets = [slots * sum(rows[:index]) for index in range(len(rows))]
        for start, row in zip(offsets, rows):
            end = round_up(start + slots * row, granule)
            if end > mapped:
                fixed.append(self.bind(base + mapped, end - mapped))
                mapped = end
        for index, (start, row) in enumerate(zip(offsets, rows)):
            self.fill(base + start, 255 if index == 2 else 0, slots * row)
        for start, row in zip(offsets[2:], rows[2:]):
            self.fill(base + start + g.max_slots * row, 255 if row == position else 0, row)

        tokens = granule // width + 1
        pages = (tokens + g.page_tokens - 1) // g.page_tokens
        head_blocks = g.kv_heads * pages
        k8_block = g.page_tokens * g.head_dim + 2 * g.page_tokens
        v4_block = (g.page_tokens * g.head_dim) // 2
        sizes = [round_up(head_blocks * size, granule) for size in (k8_block, v4_block)]
        planes = [[], []]
        for _ in range(g.full_visits):
            for plane, size in zip(planes, sizes):
                start = self.reserve(size)
                chunks = self.bind_range(
                    [(start + step, granule, None) for step in range(0, size, granule)]
                )
                self.fill(start, 0, size)
                plane.append((start, size, chunks))
        self.expect("fence", self.stream)
        for layer in zip(*planes):
            for _, _, chunks in layer:
                if len(chunks) > 1:
                    self.drop(chunks[1:])
                    del chunks[1:]
        for layer in zip(*planes):
            for start, size, chunks in layer:
                if size > granule:
                    chunks.extend(
                        self.bind_range(
                            [(start + step, granule, None) for step in range(granule, size, granule)]
                        )
                    )
                    self.fill(start + granule, 0, size - granule)
        self.expect("fence", self.stream)
        for plane in reversed(planes):
            is_reverse = (
                len(plane) > 1
                and self.index + 1 < len(self.events)
                and self.events[self.index + 1][0] == "unmap"
                and len(self.events[self.index + 1][1]) >= 2
                and self.events[self.index + 1][1][1] == plane[-1][2][-1][0]
            )
            for heap in (reversed(plane) if is_reverse else plane):
                self.close(*heap)
        self.close(base, reserved, fixed)
        return reserved + g.full_visits * sum(sizes)

    def check_other_families(self):
        g = self.granule
        for _ in range(self.other_family_count):
            base = self.reserve(2 * g)
            chunks = self.bind_range([(base, g, None), (base + g, g, None)])
            self.fill(base, 0, 2 * g)
            self.expect("fence", self.stream)
            self.drop(chunks[1:])
            del chunks[1:]
            chunks.extend(self.bind_range([(base + g, g, None)]))
            self.fill(base + g, 0, g)
            self.expect("fence", self.stream)
            self.close(base, 2 * g, chunks)
        return 2 * g if self.other_family_count else 0

    def check_transfer(self):
        g = self.granule
        source = self.reserve(5 * g)
        head, second, last = self.bind_range(
            [(source, 2 * g, None), (source + 2 * g, 2 * g, None), (source + 4 * g, g, None)]
        )
        dest = self.reserve(4 * g)
        first = self.bind(dest, g)
        self.fill(source + 2 * g, 125, 1)
        self.fill(source + 4 * g, 62, 1)
        self.expect("fence", self.stream)
        self.expect("unmap", source + 4 * g, g)
        self.expect("unmap", source + 2 * g, 2 * g)
        slab_bytes = self.fallback_slab_bytes
        slab = self.expect("malloc", None, slab_bytes)[0]
        self.acquire("buffers", slab, slab_bytes)
        retained = self.live["handles"]
        self.peaks["transfer"] = {
            "bytes": sum(size for _, size, _ in retained.values()) + slab_bytes,
            "event": self.index,
            "backing_events": [index for _, _, index in retained.values()] + [self.index],
        }
        self.fill(slab, 6, 1)
        self.fill(slab + 256, 7, 1)
        moved, tail = self.bind_range(
            [(dest + g, 2 * g, second[2]), (dest + 3 * g, g, last[2])]
        )
        host = self.expect("copy", None, dest + g, 1, 2, self.stream)[0]
        self.expect("copy", host + 1, dest + 3 * g, 1, 2, self.stream)
        self.expect("fence", self.stream)
        self.expect("free", slab)
        self.release("buffers", slab)
        self.close(dest, 4 * g, [first, moved, tail])
        self.close(source, 5 * g, [head])
        return slab_bytes + 6 * g

    def check_upload(self, page: int, file_id: tuple[int, int]):
        arena = self.expect("malloc", None, 5 * page + 13)[0]
        self.acquire("buffers", arena, 5 * page + 13)
        self.fill(arena, 1, 4 * page)
        self.fill(arena + 4 * page, 2, page + 13)
        self.expect("fence", self.stream)
        self.fill(arena, 3, 2 * page)
        storage = self.expect("malloc", None, 3 * page + 1)[0]
        self.acquire("buffers", storage, 3 * page + 1)
        self.fill(storage, 4, page + 1)
        dst = storage + page + 256

        source = self.expect("mmap", None, 4 * page, 0, 0, 0)[0]
        self.acquire("anonymous", source, 4 * page)
        self.expect("pin", source + page, 2 * page, 3)
        self.acquire("pins", source + page, 2 * page)
        self.expect("unpin", source + page)
        self.release("pins", source + page)
        self.pin(source, 4 * page)
        mapped = self.expect("host", None, 2 * page, 3)[0]
        self.acquire("mapped_host", mapped, 2 * page)
        alias = self.expect("alias", None, mapped, 0)[0]
        self.fill(alias, 5, page)
        self.expect("fence", self.stream)

        self.expect("truncate", *file_id, 2 * page)
        self.peaks["disk"] = {"bytes": 2 * page, "event": self.index}
        self.expect("write", *file_id, page, source, page, page)
        self.expect("truncate", *file_id, 2 * page - 7)
        view = self.expect("mmap", None, 2 * page - 7, 0, *file_id)[0]
        self.acquire("file", view, 2 * page - 7)

        bounce = round_up(256 * 1024 + 2 * 4096, page)
        staging = []
        for _ in range(2):
            ptr = self.expect("mmap", None, bounce, 0, 0, 0)[0]
            self.acquire("anonymous", ptr, bounce)
            self.pin(ptr, bounce)
            staging.append(ptr)
        self.expect("copy", dst, staging[0], page - 7, 1, self.stream)
        self.expect("fence", self.stream)
        self.expect("fence", self.stream)
        self.expect("copy", mapped, dst, page - 7, 2, self.stream)
        self.expect("fence", self.stream)
        for ptr in staging:
            self.unpin(ptr, bounce)
        self.expect("munmap", view, 2 * page - 7)
        self.release("file", view)
        self.expect("unhost", mapped)
        self.release("mapped_host", mapped)
        self.unpin(source, 4 * page)
        for ptr in (storage, arena):
            self.expect("free", ptr)
            self.release("buffers", ptr)
        return 2 * bounce + 6 * page

    def pin(self, address: int, size: int):
        self.expect("pin", address, size, 3)
        self.acquire("pins", address, size)
        self.expect("alias", None, address, 0)

    def unpin(self, address: int, size: int):
        self.expect("unpin", address)
        self.release("pins", address)
        self.expect("munmap", address, size)
        self.release("anonymous", address)

    def verify(self, page: int, file_id: tuple[int, int]):
        if page <= 0 or page & (page - 1) or not file_id[1]:
            raise ValueError("invalid system page or source identity")
        self.expect("begin")
        self.granule = self.expect("granule", None, 1, 0, 0)[0]
        if self.granule & (self.granule - 1):
            raise ValueError("invalid driver granularity")
        self.stream = self.expect("fence", None)[0]
        state_bytes = self.check_state()
        other_families_bytes = self.check_other_families()
        transfer_bytes = self.check_transfer()
        pinned_bytes = self.check_upload(page, file_id)
        self.expect("end")
        if self.index != len(self.events) or any(self.live.values()):
            raise ValueError(f"unfinished trace at event {self.index}")
        expected = {
            "device": max(state_bytes, other_families_bytes, transfer_bytes, 8 * page + 14),
            "virtual": max(state_bytes, other_families_bytes, 9 * self.granule),
            "transfer": transfer_bytes,
            "pinned": pinned_bytes, "host": pinned_bytes, "disk": 2 * page,
            "file_map": 2 * page - 7,
        }
        peaks = {group: entry["bytes"] for group, entry in self.peaks.items()}
        if expected != peaks:
            raise ValueError(f"expected peak requests {expected}, observed {peaks}")
        return self.peaks


def run_probe(probe: Path, out: Path, *, repo_root: Path | None = None,
              other_families: int | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    capture = out / "allocations.trace"
    summary = out / "proof.json"
    if summary.exists() or capture.exists():
        raise FileExistsError(f"choose a new evidence directory, found an earlier run in {out}")
    digest = hashlib.sha256()
    with probe.open("rb") as binary:
        for chunk in iter(lambda: binary.read(1 << 20), b""):
            digest.update(chunk)
    report = {
        "probe_sha256": digest.hexdigest(),
        "page_bytes": os.sysconf("SC_PAGE_SIZE"),
    }
    try:
        with tempfile.TemporaryDirectory(dir=out) as directory:
            path = Path(directory) / "upload.bin"
            with capture.open("x", encoding="utf-8") as log:
                result = subprocess.run([probe, path], stdout=log, stderr=subprocess.PIPE, text=True)
            if result.stderr:
                print(result.stderr, file=sys.stderr, end="")
                (out / "stderr.log").write_text(result.stderr, encoding="utf-8")
            result.check_returncode()
            stat = path.stat()
            file_id = stat.st_dev, stat.st_ino
            report["file_id"] = file_id
            if stat.st_size != 2 * report["page_bytes"] - 7:
                raise ValueError("wrong file size after final truncation")
            events = read_events(capture.read_text(encoding="utf-8"))
            report["events"] = len(events)
            report["peak_requests"] = Trace(
                events,
                other_family_count=other_families,
                repo_root=repo_root,
            ).verify(report["page_bytes"], file_id)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        report["error"] = str(err)
        raise
    finally:
        summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"PASS allocation parity, {len(events)} events, {summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="built test_allocation_trace executable")
    parser.add_argument("--out", type=Path, help="new directory for raw calls and peak evidence")
    parser.add_argument("--repo-root", type=Path, default=None, help="override repo root for C++ SSOT headers")
    parser.add_argument("--other-families", type=int, default=None,
                        help="override count of secondary families exercised in check_other_families")
    args = parser.parse_args()
    probe = args.probe.resolve()
    out = args.out or Path(tempfile.mkdtemp(prefix="allocation-", dir=probe.parent))
    run_probe(probe, out.resolve(), repo_root=args.repo_root, other_families=args.other_families)


if __name__ == "__main__":
    main()
