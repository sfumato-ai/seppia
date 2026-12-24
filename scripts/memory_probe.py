"""GDB probe for the Linux x86-64 release binary. Read arguments at symbol entry, before the prologue."""

import hashlib
import json
import struct

import gdb


def log(event, **fields):
    entry = dict(event=event, thread=gdb.selected_thread().ptid[1], **fields)
    gdb.write("memory_probe " + json.dumps(entry, separators=(",", ":")) + "\n")
    gdb.flush()


def reg(name):
    return int(gdb.newest_frame().read_register(name))


def read(address, size):
    return gdb.selected_inferior().read_memory(address, size)


def frames():
    frame = gdb.newest_frame()
    while frame:
        yield frame.name() or ""
        frame = frame.older()


class Probe(gdb.Breakpoint):
    def __init__(self, symbol, observe):
        address = gdb.parse_and_eval(f"&'{symbol}'")
        super().__init__(f"*{int(address):#x}", internal=True)
        self.observe = observe

    def stop(self):
        try:
            self.observe()
        except Exception as exc:
            log("error", detail=str(exc))
            return True
        return False


class GraphCall(gdb.FinishBreakpoint):
    def __init__(self, operation):
        super().__init__(gdb.newest_frame(), internal=True)
        self.operation = operation
        self.first, self.second = reg("rdi"), reg("rsi")
        stack = list(frames())
        self.decode = any(tag in frame for frame in stack for tag in
                          ("::run_or_replay_step(", "::run_step_graph(", "::run_step_impl("))
        if any("Sampler::" in frame for frame in stack):
            self.decode = False

    def stop(self):
        status = reg("eax")
        fields = {}
        if self.operation == "instantiate":
            fields["topology"] = self.second
            fields["handle"] = 0 if status else struct.unpack("<Q", read(self.first, 8))[0]
        elif self.operation in ("capture", "end"):
            fields["stream"] = self.first
            if self.operation == "end" and not status:
                fields["topology"], = struct.unpack("<Q", read(self.second, 8))
        else:
            fields["handle"] = self.first
        log(self.operation, status=status, decode=self.decode, **fields)
        return False


def prefill():
    # PrefillRequest begins with two std::spans followed by int start_pos.
    pointer, count, start = struct.unpack("<QQ16xi", read(reg("rsi"), 36))
    if not 0 < count <= 16384:
        raise ValueError(f"invalid prefill span {count}")
    log("input", start=start, rows=count, digest=hashlib.sha256(read(pointer, count * 4)).hexdigest())


def wide_res_init():
    if any("::prefill(" in name for name in frames()):
        log("chunk", rows=reg("edx"), dim=reg("ecx"))
    elif reg("edx") == 1:
        log("eager", rows=1)


def deepseek_forward():
    if any("::run_step_impl(" in name for name in frames()):
        args, = struct.unpack("<Q", read(reg("rsp") + 8, 8))
        rows, = struct.unpack("<i", read(args, 4))
        log("eager", rows=rows)


def expert_lookup():
    count = reg("rcx")
    if not 0 < count <= 65536:
        raise ValueError(f"invalid expert span {count}")
    ids = set(struct.unpack(f"<{count}i", read(reg("rdx"), count * 4)))
    log("lookup", layer=reg("rsi"), unique=len(ids))


def expert_transfer(kind):
    if any("::fetch_nvme_experts_batch(" in name for name in frames()):
        # DirectReadOp and DmaCopy each end with a host address and byte count.
        count = reg("rdx")
        if not 0 < count <= 4096:
            raise ValueError(f"invalid transfer count {count}")
        ranges = [(ptr, size) for ptr, size in struct.iter_unpack("<8xQQ", read(reg("rsi"), count * 24))]
        log(kind, ranges=ranges)


def install():
    if gdb.selected_inferior().architecture().name() != "i386:x86-64":
        raise RuntimeError("memory probe requires x86-64 System V")
    for api, event in (("BeginCapture", "capture"), ("BeginCaptureToGraph", "capture"),
                       ("EndCapture", "end")):
        Probe("cudaStream" + api, lambda op=event: GraphCall(op))
    for api, event in (("Instantiate", "instantiate"), ("InstantiateWithFlags", "instantiate"),
                       ("Upload", "upload"), ("Launch", "launch"), ("ExecDestroy", "destroy")):
        try:
            Probe("cudaGraph" + api, lambda op=event: GraphCall(op))
        except gdb.error:
            if api != "InstantiateWithFlags":
                raise
    Probe("seppia::kernels::blas::prewarm", lambda: log("blas", device=reg("edi")))
    Probe("seppia::engine::Loop::worker_main", lambda: log("worker"))
    Probe("seppia::models::nemochonk::NemochonkRuntime::prefill", prefill)
    Probe("seppia::models::nemochonk::kernels_nc::wide_res_init", wide_res_init)
    Probe("seppia::models::deepseek::run_forward", deepseek_forward)
    Probe("seppia::models::ExpertTier::resolve_and_fetch_nvme", expert_lookup)
    Probe("seppia::models::ExpertTier::fetch_nvme_experts_batch",
          lambda: log("miss", layer=reg("rsi"), count=reg("rcx")))
    Probe("seppia::os::MappedFile::read_direct_batch", lambda: expert_transfer("read"))
    Probe("seppia::cuda::DmaBatch::copy_async", lambda: expert_transfer("dma"))
    pid = gdb.selected_inferior().pid
    if pid:
        with open(f"/proc/{pid}/cmdline", "rb") as command:
            log("attached", pid=pid, argv=command.read().decode().removesuffix("\0").split("\0"))


install()
