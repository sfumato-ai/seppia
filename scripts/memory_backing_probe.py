"""Load in GDB after memory_probe.py. Linux x86-64 ABI of VmmChunk, Table, Cache, ExpertTier and Spill."""

from __future__ import annotations

import json
import struct

try:
    import gdb  # type: ignore[import-not-found]
except ModuleNotFoundError:
    gdb = None

VMM_MAP_SYMBOL = "seppia::cuda::VmmChunk::map_only"
TIER_INIT_SYMBOL = "seppia::moe::ExpertTier::init"
FREEZE_SYMBOL = "seppia::engine::Loop::Impl::worker_main"

BACKING_SYMBOLS: tuple[tuple[str, str], ...] = (
    ("cudaMalloc", "alloc"),
    ("cudaFree", "free"),
    ("seppia::kernels::moe::cache::seed", "seed"),
    ("seppia::moe::Cache::fill", "fill"),
    ("seppia::moe::ExpertTier::plane_gpu_base", "plane"),
    ("seppia::moe::ExpertTier::table(unsigned long)", "tier"),
    ("seppia::moe::Spill::live_slots", "spill"),
)

# sizeof(seppia::moe::ExpertLayerSpec) = 336 on Linux x86-64:
#   32B ints + 1B bool + 7B pad -> planes[6] at +40 (each 48B, stride_bytes at +0) -> plane_count at +328.
EXPERT_LAYER_SPEC_BYTES = 336
EXPERT_LAYER_PLANES_OFFSET = 40
EXPERT_PLANE_SPEC_BYTES = 48
EXPERT_LAYER_PLANE_COUNT_OFFSET = 328
MAX_PLANES = 6

tier_layer_strides: dict[tuple[int, int], list[int]] = {}


def all_backing_symbols() -> tuple[str, ...]:
    return (VMM_MAP_SYMBOL, TIER_INIT_SYMBOL, FREEZE_SYMBOL) + tuple(sym for sym, _ in BACKING_SYMBOLS)


def record(op, **fields):
    entry = dict(event=op, thread=gdb.selected_thread().ptid[1], **fields)
    gdb.write("memory_backing " + json.dumps(entry, separators=(",", ":")) + "\n")
    gdb.flush()


def table(address):
    # Table has 7 pointers, its int metadata, then 6 {src,dst,stride} planes.
    raw = read(address, 228)
    experts, slots, live, fetch = struct.unpack_from("<4i", raw, 56)
    count, = struct.unpack_from("<i", raw, 224)
    if not (0 <= live <= slots <= experts <= 1024 and 0 <= fetch < experts and 1 <= count <= MAX_PLANES):
        raise ValueError(f"invalid Table layout: {experts}, {slots}, {live}, {fetch}, {count}")
    planes = list(struct.iter_unpack("<8xQQ", raw[80:80 + count * 24]))
    return dict(table=address, experts=experts, slots=slots, live=live, fetch=fetch, planes=planes)


def table_strides(address) -> list[int]:
    raw = read(address, 228)
    count, = struct.unpack_from("<i", raw, 224)
    if not 0 <= count <= MAX_PLANES:
        return []
    return [stride for _, stride in struct.iter_unpack("<8xQQ", raw[80:80 + count * 24]) if stride > 0]


def bank(address):
    # seppia::moe::Cache: planes (24B), layers (24B), tables (24B) in libstdc++ vector triples.
    base, end, tables, limit = struct.unpack("<QQ8xQQ", read(address + 24, 40))
    n = (limit - tables) // 8
    if not (0 <= n <= 1024 and end - base == n * 16 and limit - tables == n * 8):
        raise ValueError("invalid moe::Cache vectors")
    if n == 0:
        return []
    layers = struct.iter_unpack("<iiii", read(base, 16 * n))
    pointers = struct.unpack(f"<{n}Q", read(tables, n * 8))
    return [dict(layer=i, floor=floor, maximum=maximum, **table(ptr))
            for (i, floor, maximum, _), ptr in zip(layers, pointers)]


def watch_tier_init():
    # ExpertTier::init(int primary_device_id, std::span<const ExpertLayerSpec> layers, ...)
    owner = reg("rdi")
    layers_ptr = reg("rdx")
    layer_count = reg("rcx")
    if not 0 <= layer_count <= 1024:
        raise ValueError(f"invalid ExpertTier::init layer count {layer_count}")
    for idx in range(layer_count):
        raw = read(layers_ptr + idx * EXPERT_LAYER_SPEC_BYTES, EXPERT_LAYER_SPEC_BYTES)
        plane_count, = struct.unpack_from("<i", raw, EXPERT_LAYER_PLANE_COUNT_OFFSET)
        if not 0 <= plane_count <= MAX_PLANES:
            raise ValueError(f"invalid ExpertLayerSpec plane_count {plane_count}")
        strides = [
            struct.unpack_from("<Q", raw, EXPERT_LAYER_PLANES_OFFSET + p * EXPERT_PLANE_SPEC_BYTES)[0]
            for p in range(plane_count)
        ]
        tier_layer_strides[(owner, idx)] = strides


if gdb is not None:
    class Witness(gdb.FinishBreakpoint):
        def __init__(self, op):
            super().__init__(gdb.newest_frame(), internal=True)
            self.op, self.ptr, self.arg = op, reg("rdi"), reg("rsi")
            if op == "fill":
                record("base", bank=self.ptr, layers=bank(self.ptr))
            elif op == "plane":
                self.plane = reg("edx")
            elif op == "alloc":
                self.owner = next((name.split("(")[0] for name in frames() if "seppia::models::" in name), "")

        def stop(self):
            try:
                op = self.op
                if op in ("alloc", "free"):
                    if not reg("eax"):
                        if op == "alloc":
                            ptr, = struct.unpack("<Q", read(self.ptr, 8))
                            record(op, base=ptr, size=self.arg, owner=self.owner)
                        elif self.ptr:
                            record(op, base=self.ptr)
                elif op == "map":
                    handle, size, device, bound = struct.unpack("<QQi4xQ", read(self.ptr, 32))
                    if bound != self.arg:
                        raise ValueError("unexpected physical range after VMM operation")
                    record(op, handle=handle, size=size, device=device, base=bound)
                elif op == "unmap":
                    record(op, base=self.ptr, size=self.arg, status=reg("eax"))
                elif op == "fill":
                    record(op, bank=self.ptr, layers=bank(self.ptr))
                elif op == "seed":
                    record(op, **table(self.ptr))
                elif op == "plane":
                    record(op, owner=self.ptr, layer=self.arg, index=self.plane, base=reg("rax"))
                elif op == "tier":
                    ptr = reg("rax")
                    experts, slots, live, fetch = struct.unpack("<4i", read(ptr + 56, 16))
                    strides = tier_layer_strides.get((self.ptr, self.arg)) or table_strides(ptr)
                    record(op, owner=self.ptr, layer=self.arg, table=ptr, experts=experts,
                           slots=slots, live=live, fetch=fetch, strides=strides)
                elif op == "spill":
                    record(op, layer=self.arg, live=reg("eax"))
            except Exception as exc:
                record("error", detail=str(exc))
                return True
            return False


def watch_map():
    # The driver is loaded lazily. drop() may call cuMemUnmap directly after inlining.
    global unmap
    if unmap is None:
        unmap = Probe("cuMemUnmap", lambda: Witness("unmap"))
        backing_hooks.append(unmap)
    Witness("map")


def freeze_backing():
    for hook in backing_hooks:
        hook.enabled = False
    record("complete")


def install_backing():
    global unmap, backing_hooks
    unmap = None
    backing_hooks = [
        Probe(VMM_MAP_SYMBOL, watch_map),
        Probe(TIER_INIT_SYMBOL, watch_tier_init),
    ]
    for symbol, operation in BACKING_SYMBOLS:
        try:
            backing_hooks.append(Probe(symbol, lambda op=operation: Witness(op)))
        except gdb.error:
            if operation != "spill":
                raise
    Probe(FREEZE_SYMBOL, freeze_backing)


unmap = None
backing_hooks: list = []

if gdb is not None:
    install_backing()
