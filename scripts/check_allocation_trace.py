#!/usr/bin/env python3
"""Check real allocation, mapping, transfer and release calls on Linux CUDA builds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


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
    def __init__(self, events: list[tuple[str, tuple[int, ...]]]):
        self.events = events
        self.index = 0
        self.live = {}
        self.peaks = {}
        self.granule = 0
        self.stream = 0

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
        steps, sliding, width, hidden = 48, 40, 8 * 128, 2304
        ring = sliding * 1024 * width * 2
        position = sliding * 1024 * 8
        kv = steps * 3 * width * 4
        conv = steps * 3 * hidden * 4
        rows = [ring, ring, position, kv, kv, conv, conv]
        reserved = round_up(3 * sum(rows), granule)
        base = self.reserve(reserved)
        fixed = []
        mapped = 0
        offsets = [3 * sum(rows[:index]) for index in range(len(rows))]
        for start, row in zip(offsets, rows):
            end = round_up(start + 3 * row, granule)
            if end > mapped:
                fixed.append(self.bind(base + mapped, end - mapped))
                mapped = end
        for index, (start, row) in enumerate(zip(offsets, rows)):
            self.fill(base + start, 255 if index == 2 else 0, 3 * row)
        for start, row in zip(offsets[2:], rows[2:]):
            self.fill(base + start + 2 * row, 255 if row == position else 0, row)

        tokens = granule // 1024 + 1
        pages = (tokens + 15) // 16
        head_blocks = 8 * pages
        sizes = [round_up(head_blocks * size, granule) for size in (16 * 128 + 32, 8 * 128)]
        planes = [[], []]
        for _ in range(steps - sliding):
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
        return reserved + (steps - sliding) * sum(sizes)

    def check_other_families(self):
        g = self.granule
        for _ in range(5):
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
        return 2 * g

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
        slab_bytes = 16 * 1024**2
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


def run_probe(probe: Path, out: Path) -> None:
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
            report["peak_requests"] = Trace(events).verify(report["page_bytes"], file_id)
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
    args = parser.parse_args()
    probe = args.probe.resolve()
    out = args.out or Path(tempfile.mkdtemp(prefix="allocation-", dir=probe.parent))
    run_probe(probe, out.resolve())


if __name__ == "__main__":
    main()
