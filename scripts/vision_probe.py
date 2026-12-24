"""Read-only GDB observations of the Linux x86-64 serving worker, without CUDA hooks.

Uses the System V ABI and libstdc++ vector/span layouts. Keep these reads at
function entry (before register reuse). Any unsupported layout fails the run.
"""

import hashlib
import json
import struct
import time

import gdb

slot_epochs = {}


def log(kind, **fields):
    row = dict(kind=kind, ns=time.monotonic_ns(), **fields)
    gdb.write("vision_probe " + json.dumps(row, separators=(",", ":")) + "\n")
    gdb.flush()


def reg(name):
    return int(gdb.newest_frame().read_register(name))


def read(pointer, size):
    return gdb.selected_inferior().read_memory(pointer, size)


def unpack(fmt, address):
    return struct.unpack("<" + fmt, read(address, struct.calcsize("<" + fmt)))


def prompt_key(data, count):
    if not 0 < count <= 2**24:
        raise ValueError(f"invalid prompt length {count}")
    return hashlib.sha256(read(data, count * 4)).hexdigest()


def request_id():
    # Scheduler::run_job installs the caller's X-Request-Id in thread-local
    # LogContext. Its first field is a libstdc++ string_view (length, data).
    address = gdb.parse_and_eval("&'seppia::log::(anonymous namespace)::t_current_ctx'")
    context, = unpack("Q", int(address))
    if not context:
        return ""
    count, data = unpack("QQ", context)
    if not 0 < count <= 128:
        raise ValueError(f"invalid request id length {count}")
    return bytes(read(data, count)).decode("ascii")


class ReturnStats(gdb.FinishBreakpoint):
    """Match the caller's Prompt to GenerateStats, including client disconnects."""

    def __init__(self):
        # Hidden struct return in rdi, this in rsi, Prompt const& in rdx.
        super().__init__(gdb.newest_frame(), internal=True)
        self.out = reg("rdi")
        self.request_id = request_id()
        self.key = prompt_key(*unpack("QQ", reg("rdx")))

    def stop(self):
        prompt, reused, _, generated, finish = unpack("4i46xB", self.out)
        log("finish", key=self.key, id=self.request_id, prompt=prompt, reused=reused, generated=generated,
            finish=("stop", "length", "context", "cancelled")[finish])
        return False


def prefill():
    # ActiveReq starts with shared_ptr<Request>, slot_id. Request starts with
    # id, vector<int32_t>, vector<PromptImage>, vector<tier::ImageDigest>.
    request, slot = unpack("Q8xi", reg("rsi"))
    epoch, data, end, begin_img, end_img = unpack("3Q32x2Q", request)
    count, remainder = divmod(end_img - begin_img, 40)
    if remainder or not 0 <= count <= 16 or not 0 <= slot < 64 or epoch < 1:
        raise ValueError(f"invalid prefill slot {slot}, image count {count}")
    slot_epochs[slot] = epoch
    if not count:
        return
    chunk, end_pos = unpack("ii", reg("rdx"))
    processed, cancelled = unpack("iB", reg("rcx") + 8)
    if cancelled:
        return
    if processed != chunk or not 0 < chunk <= end_pos:
        raise ValueError(f"invalid processed rows {processed}/{chunk} at {end_pos}")
    images = []
    for pos, tokens, *words in struct.iter_unpack("<ii4Q", read(begin_img, count * 40)):
        images.append([pos, tokens, struct.pack(">4Q", *words).hex()])
    log("prefill", epoch=epoch, slot=slot, key=prompt_key(data, (end - data) // 4),
        start=end_pos - chunk, end=end_pos, images=images)


def begin_decode():
    global start_ns
    start_ns = time.monotonic_ns()


def committed():
    # commit_batch_results follows a successful step_batch. Its first span
    # counts active slots. The second span can have padding up to 64 lanes.
    count, data, capacity = reg("rdx"), reg("rcx"), reg("r8")
    if not 0 < count <= capacity <= 64:
        raise ValueError(f"invalid decode width {count}/{capacity}")
    slots = []
    for slot, _, _, _, _, draft, offset in struct.iter_unpack("<7i", read(data, count * 28)):
        if not 0 <= slot < 64 or draft or offset != len(slots):
            raise ValueError(f"unexpected plain decode slot {slot}, draft {draft}, offset {offset}")
        slots.append(slot)
    log("decode", start_ns=start_ns, slots=slots, epoch_ids=[slot_epochs[s] for s in slots])


class Probe(gdb.Breakpoint):
    def __init__(self, symbol, observe):
        address = gdb.parse_and_eval(f"&'seppia::engine::Loop::{symbol}'")
        super().__init__(f"*{int(address):#x}", internal=True)
        self.observe = observe

    def stop(self):
        try:
            self.observe()
        except Exception as exc:
            log("error", detail=str(exc))
            return True
        return False


if gdb.selected_inferior().architecture().name() != "i386:x86-64":
    raise RuntimeError("vision probe requires x86-64 System V")
Probe("generate", ReturnStats)
Probe("finish_prefill_slot", prefill)
Probe("step_batched_decode", begin_decode)
Probe("commit_batch_results", committed)
log("installed")
