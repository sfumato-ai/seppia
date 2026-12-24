"""Load in GDB after memory_probe.py. Linux x86-64 ABI of VmmChunk, Table and MoeCacheBank."""

import json
import struct
import gdb


def record(op, **fields):
    entry = dict(event=op, thread=gdb.selected_thread().ptid[1], **fields)
    gdb.write("memory_backing " + json.dumps(entry, separators=(",", ":")) + "\n")
    gdb.flush()


def table(address):
    # Table has 7 pointers, its int metadata, then 6 {src,dst,stride} planes.
    raw = read(address, 228)
    experts, slots, live, fetch = struct.unpack_from("<4i", raw, 56)
    count, = struct.unpack_from("<i", raw, 224)
    if not (0 <= live <= slots <= experts <= 1024 and 0 <= fetch < experts and 1 <= count <= 6):
        raise ValueError(f"invalid Table layout: {experts}, {slots}, {live}, {fetch}, {count}")
    planes = list(struct.iter_unpack("<8xQQ", raw[80:80 + count * 24]))
    return dict(table=address, experts=experts, slots=slots, live=live, fetch=fetch, planes=planes)


def bank(address):
    # libstdc++ vector triples, with layers and table pointers in the same order.
    base, end, tables, limit = struct.unpack("<QQ8xQQ", read(address + 24, 40))
    n = (limit - tables) // 8
    if not (0 <= n <= 1024 and end - base == n * 16 and limit - tables == n * 8):
        raise ValueError("invalid MoeCacheBank vectors")
    if n == 0:
        return []
    layers = struct.iter_unpack("<iiii", read(base, 16 * n))
    pointers = struct.unpack(f"<{n}Q", read(tables, n * 8))
    return [dict(layer=i, floor=floor, maximum=maximum, **table(ptr))
            for (i, floor, maximum, _), ptr in zip(layers, pointers)]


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
                record(op, owner=self.ptr, layer=self.arg, table=ptr, experts=experts,
                       slots=slots, live=live, fetch=fetch)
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


unmap = None
backing_hooks = [Probe("seppia::cuda::VmmChunk::map", watch_map)]
for symbol, operation in (("cudaMalloc", "alloc"), ("cudaFree", "free"),
                          ("seppia::kernels::moe::cache::seed", "seed"),
                          ("seppia::model::MoeCacheBank::fill", "fill"),
                          ("seppia::models::ExpertTier::plane_gpu_base", "plane"),
                          ("seppia::models::ExpertTier::table(unsigned long)", "tier"),
                          ("seppia::models::SpillMoe::live_slots", "spill")):
    backing_hooks.append(Probe(symbol, lambda op=operation: Witness(op)))
Probe("seppia::engine::Loop::worker_main", freeze_backing)
