"""GDB probe for Linux x86-64 release binaries. Read arguments at symbol entry, before the prologue."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import gate_contract

try:
    import gdb  # type: ignore[import-not-found]
except ModuleNotFoundError:
    gdb = None

MAX_PREFILL_TOKENS = 1 << 22
MAX_PREFILL_BATCH = 64

DECODE_FRAME_TAGS: tuple[str, ...] = (
    "::run_or_replay_step(",
    "::run_step_graph(",
    "::run_step_graphed(",
    "::run_step_impl(",
    "::run_step(",
)

SAMPLER_FRAME_TAGS: tuple[str, ...] = (
    "Sampler::",
    "SlotSampler::",
)

CORE_PROBE_SYMBOLS: tuple[str, ...] = (
    "seppia::kernels::blas::prewarm",
    "seppia::engine::Loop::Impl::worker_main",
    "seppia::moe::ExpertTier::resolve_and_fetch_nvme",
    "seppia::moe::ExpertTier::fetch_nvme_experts_batch",
    "seppia::os::MappedFile::read_direct_batch",
    "seppia::cuda::DmaBatch::copy_async",
)

OPTIONAL_DISPATCH_SYMBOLS: tuple[str, ...] = (
    "seppia::models::nemochonk::kernels::wide_res_init",
    "seppia::models::deepseek::run_forward",
    "seppia::nn::Embedding::forward(seppia::nn::Ctx&, int const*, int, seppia::nn::Tensor<__nv_bfloat16>)",
    "seppia::nn::Embedding::forward_host(seppia::nn::Ctx&, std::span<int const, 18446744073709551615ul>, seppia::nn::Tensor<__nv_bfloat16>)",
    "seppia::kernels::dense::embed(long const*, int, seppia::weights::Dense const&, float const*, void*, seppia::gpu::Paths const&, void*)",
)


def family_prefill_symbols(families: tuple[str, ...] | None = None) -> tuple[str, ...]:
    resolved = families if families is not None else gate_contract.parse_runtime_families()
    return tuple(f"seppia::models::{family}::Model::prefill" for family in resolved)


def all_probe_symbols(families: tuple[str, ...] | None = None) -> tuple[str, ...]:
    return CORE_PROBE_SYMBOLS + family_prefill_symbols(families) + OPTIONAL_DISPATCH_SYMBOLS


def is_decode_stack(stack: list[str]) -> bool:
    if any(tag in frame for frame in stack for tag in SAMPLER_FRAME_TAGS):
        return False
    return any(tag in frame for frame in stack for tag in DECODE_FRAME_TAGS)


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


if gdb is not None:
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
            self.decode = is_decode_stack(list(frames()))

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
    # Model::prefill(std::span<const PrefillRequest> reqs, ...) passes reqs.data() in rsi, reqs.size() in rdx.
    req_count = reg("rdx")
    if req_count == 0:
        return
    if not 0 < req_count <= MAX_PREFILL_BATCH:
        raise ValueError(f"invalid prefill request batch {req_count}")
    # PrefillRequest begins with std::span<const int32_t> tokens, std::span<const PromptImage>, int start_pos.
    pointer, count, start = struct.unpack("<QQ16xi", read(reg("rsi"), 36))
    if not 0 < count <= MAX_PREFILL_TOKENS:
        raise ValueError(f"invalid prefill span {count}")
    log("input", start=start, rows=count, digest=hashlib.sha256(read(pointer, count * 4)).hexdigest())


def wide_res_init():
    stack = list(frames())
    if any("::prefill" in name for name in stack):
        log("chunk", rows=reg("edx"), dim=reg("ecx"))
    elif reg("edx") == 1:
        log("eager", rows=1)


def deepseek_forward():
    if any("::run_step_impl(" in name for name in frames()):
        args, = struct.unpack("<Q", read(reg("rsp") + 8, 8))
        rows, = struct.unpack("<i", read(args, 4))
        log("eager", rows=rows)


def _emit_generic_embed(rows: int, dim: int, ctx_ptr: int | None) -> None:
    if rows <= 0 or dim <= 0:
        return
    if ctx_ptr is not None:
        scratch_base, = struct.unpack("<Q", read(ctx_ptr, 8))
        if scratch_base == 0:
            return
    stack = list(frames())
    if any("::nemochonk::" in name or "::deepseek::" in name for name in stack):
        return
    if any(tag in name for name in stack for tag in SAMPLER_FRAME_TAGS):
        return
    if any("::prefill" in name for name in stack):
        log("chunk", rows=rows, dim=dim)
    elif rows == 1:
        log("eager", rows=1)


def generic_embedding_forward():
    # Embedding::forward(Ctx& c, const int32_t* token_ids, int tokens, Tensor<Bf16> out)
    # Embedding.table is weights::Dense; rows/cols are ints after 4 pointers (offset 32, 36).
    this_ptr = reg("rdi")
    ctx_ptr = reg("rsi")
    rows = reg("ecx")
    _, dim = struct.unpack("<ii", read(this_ptr + 32, 8))
    _emit_generic_embed(rows, dim, ctx_ptr)


def generic_embedding_forward_host():
    # Embedding::forward_host(Ctx& c, std::span<const int32_t> host_token_ids, Tensor<Bf16> out)
    this_ptr = reg("rdi")
    ctx_ptr = reg("rsi")
    rows = reg("rcx")
    _, dim = struct.unpack("<ii", read(this_ptr + 32, 8))
    _emit_generic_embed(rows, dim, ctx_ptr)


def generic_dense_embed():
    # kernels::dense::embed(const int64_t* tokens, int m, const weights::Dense& table, ...)
    rows = reg("esi")
    table_ptr = reg("rdx")
    _, dim = struct.unpack("<ii", read(table_ptr + 32, 8))
    _emit_generic_embed(rows, dim, None)


def expert_lookup():
    count = reg("rcx")
    if not 0 < count <= 65536:
        raise ValueError(f"invalid expert span {count}")
    ids = set(struct.unpack(f"<{count}i", read(reg("rdx"), count * 4)))
    log("lookup", layer=reg("rsi"), unique=len(ids))


def expert_transfer(kind):
    if any("::fetch_nvme_experts_batch(" in name for name in frames()):
        # DirectReadOp and core::Copy each end with a host address and byte count.
        count = reg("rdx")
        if not 0 < count <= 4096:
            raise ValueError(f"invalid transfer count {count}")
        ranges = [(ptr, size) for ptr, size in struct.iter_unpack("<8xQQ", read(reg("rsi"), count * 24))]
        log(kind, ranges=ranges)


def _try_probe(symbol, observe):
    try:
        return Probe(symbol, observe)
    except gdb.error:
        return None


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
    Probe("seppia::engine::Loop::Impl::worker_main", lambda: log("worker"))
    attached_prefills = 0
    for symbol in family_prefill_symbols():
        if _try_probe(symbol, prefill) is not None:
            attached_prefills += 1
    if attached_prefills == 0:
        raise RuntimeError("memory probe found no Model::prefill symbol")
    _try_probe("seppia::models::nemochonk::kernels::wide_res_init", wide_res_init)
    _try_probe("seppia::models::deepseek::run_forward", deepseek_forward)
    _try_probe(
        "seppia::nn::Embedding::forward(seppia::nn::Ctx&, int const*, int, seppia::nn::Tensor<__nv_bfloat16>)",
        generic_embedding_forward,
    )
    _try_probe(
        "seppia::nn::Embedding::forward_host(seppia::nn::Ctx&, std::span<int const, 18446744073709551615ul>, seppia::nn::Tensor<__nv_bfloat16>)",
        generic_embedding_forward_host,
    )
    _try_probe(
        "seppia::kernels::dense::embed(long const*, int, seppia::weights::Dense const&, float const*, void*, seppia::gpu::Paths const&, void*)",
        generic_dense_embed,
    )
    Probe("seppia::moe::ExpertTier::resolve_and_fetch_nvme", expert_lookup)
    Probe("seppia::moe::ExpertTier::fetch_nvme_experts_batch",
          lambda: log("miss", layer=reg("rsi"), count=reg("rcx")))
    Probe("seppia::os::MappedFile::read_direct_batch", lambda: expert_transfer("read"))
    Probe("seppia::cuda::DmaBatch::copy_async", lambda: expert_transfer("dma"))
    pid = gdb.selected_inferior().pid
    if pid:
        with open(f"/proc/{pid}/cmdline", "rb") as command:
            log("attached", pid=pid, argv=command.read().decode().removesuffix("\0").split("\0"))


if gdb is not None:
    install()
