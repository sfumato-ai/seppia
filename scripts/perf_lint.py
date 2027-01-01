#!/usr/bin/env python3
"""Static performance & correctness linter for seppia (src/ & include/).

Ported 1:1 from tela and extended for LLM decode and layer-boundary invariants:
fails (exit 1) on ANY unannotated violation with zero baseline file and zero
file-level exemptions. Route routine cold-path syncs/pins through semantic
core helpers (`cuda::sync_download`, `cuda::sync_setup`, `cuda::sync_diagnostic`,
`cuda::drain_teardown`, `cuda::try_pin`); reserve `// perf-lint-ok: <reason>`
strictly for irreducible raw barriers (VMM teardown, bench timing fences).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import gate_contract as _gate_contract  # noqa: E402
SCAN_ROOTS = (ROOT / "src", ROOT / "include")

HOT_DIRS = (
    "src/nn/",
    "src/lora/",
    "src/models/",
    "src/kernels/",
    "src/tier/",
    "src/weights/",
    "src/engine/live.cpp",
    "src/engine/loop.",
    "src/engine/loop_",
    "src/engine/loop/",
    "src/engine/validate.",
)
PIN_DIRS = (
    "src/nn/",
    "src/lora/",
    "src/models/",
    "src/tier/",
    "src/weights/",
    "src/engine/live.cpp",
    "src/engine/loop.",
    "src/engine/loop_",
    "src/engine/loop/",
    "src/engine/validate.",
)
KERNEL_NN_DIRS = ("src/kernels/", "src/nn/")
TEXT_DIRS = ("src/text/",)
LORA_DIRS = ("src/lora/",)
WEIGHTS_DIRS = ("src/weights/",)
COMMON_MODELS_DIR = "src/models/common/"
REGISTRY_FILE = "src/models/common/registry.cpp"
MODEL_H_FILE = "src/models/common/model.h"
GETENV_ALLOWED_PREFIXES = ("src/cli/", "src/engine/options.cpp", "src/core/os.", "src/core/os/")
LT_ALLOWED_FILES = {"src/kernels/blas/blas.cpp"}
RAW_SM_DISPATCH_ALLOWED_FILES = {
    "src/cuda/device.cpp",
    "src/mem/profile.cpp",
    "src/kernels/blas/blas.cpp",
}
RAW_HOST_PIN_ALLOWED_FILES = {"src/cuda/buffer.cpp"}
RAW_MEMCPY_BATCH_ALLOWED_FILES = {"src/cuda/dma.cpp"}
RAW_MEM_GET_INFO_ALLOWED_FILES = {"src/cuda/probe.cpp"}
RAW_VRAM_INFO_ALLOWED_FILES = {
    "src/cuda/probe.cpp",
    "src/cuda/probe.h",
    "src/cuda/heap.cpp",
    "src/cuda/device.cpp",
    "src/cli/doctor.cpp",
}
RAW_VRAM_INFO_SIZING_RE = re.compile(r"\b(?:try_)?device_vram_info\s*\(")
PROBE_LIVE_OS_QUERY_RE = re.compile(
    r"\bos::(?:host_mem_info|ram_available_bytes|ram_total_bytes|host_capacity)\s*\("
)
FAIL_OPEN_RAM_HEADROOM_RE = re.compile(r"\bif\s*\(\s*mem\.total_bytes\s*==\s*0\s*\)\s*return\s+true\s*;")
RAW_OS_RAM_PAIR_DIRS = ("src/core/", "src/cuda/", "src/mem/", "src/tier/", "src/nn/", "src/models/", "src/engine/")
CONSERVATION_SLACK_RE = re.compile(
    r"\+\s*(?:\(\s*(?:std::size_t\s*\{\s*64\s*\}|64(?:ULL|UL|u|U)?)\s*<<\s*30\s*\)|64\s*\*\s*k_gib)"
)
RAW_DEVICE_VRAM_INFO_DIRS = ("src/models/", "src/nn/", "src/tier/", "src/engine/", "src/lora/", "src/weights/")
MODELS_HOST_STEMS = frozenset({"probe", "prompt", "names", "arch", "registry", "host_table", "suffix", "config"})
PERF_LOG_ALLOWED_FILES = {"src/core/perf.cpp"}
UNCHECKED_JSON_PARSE_ALLOWED_FILES = {"src/core/json.h"}
SHARED_MODEL_LEAK_DIRS = (
    "src/core/", "src/cuda/", "src/mem/", "src/tier/", "src/spec/",
    "src/moe/", "src/vision/", "src/engine/", "src/serve/", "include/seppia/",
)
MODEL_LEAK_LEGACY_ALLOWLIST: dict[str, int] = {
    "include/seppia/model_config.h": 3,
    "include/seppia/spec.h": 2,
    "src/engine/options.cpp": 5,
    "src/engine/options.h": 1,
    "src/lora/stack_parse.cpp": 1,
    "src/mem/profile.cpp": 5,
    "src/spec/verify.cpp": 1,
}
STATIC_GPU_BUFFER_LEGACY_ALLOWLIST: dict[str, int] = {}

PERF_SHADOW_FIELDS = (
    "decode_graph",
    "spec_graph",
    "mega_graph",
    "wide_suffix",
    "batch_tree",
    "l2_hints",
    "l2_persist",
    "prefill_gemm_pin",
    "sliding_l2_split",
    "moe_mma",
    "kv_format",
    "reuse",
    "reused",
    "prefilled",
    "generated",
    "accept",
    "prefill",
    "decode",
    "ttft",
    "total",
    "vram",
    "spill_mode",
    "spill_hit",
    "cpu_misses",
    "promotions",
    "m_cross",
    "kv_res",
)
NOTE_SHADOW_RE = re.compile(
    r'\bnote\s*\(\s*"(' + "|".join(re.escape(f) for f in PERF_SHADOW_FIELDS) + r')"'
)
RAW_PERF_LOG_RE = re.compile(
    r'\b(?:log::(?:info|warn|error|debug|record)|std::(?:fprintf|printf|fwrite)|fprintf|printf|fwrite)\s*\([^;\n]*"\[seppia:perf(?::warn)?\]'
)
UNCHECKED_JSON_PARSE_RE = re.compile(
    r"\b(?:nlohmann::(?:basic_|ordered_)?json|OJson|JsonT?)::parse\s*\("
)

ALLOW_RE = re.compile(r"//\s*(?:perf-lint-ok:\s*(.+)|perf-lint:\s*allow\s*\(([^)]+)\))")
DEVICE_SYNC_RE = re.compile(r"\bcudaDeviceSynchronize\s*\(")
HOT_SYNC_ALLOC_RE = re.compile(
    r"\b(cudaStreamSynchronize|cudaMalloc|cudaFree|cudaMallocAsync|cudaFreeAsync|cudaMallocManaged"
    r"|cudaMemcpy|cudaMemset|cudaMemcpy2D|cudaMemset2D)\s*\("
)
UNCHECKED_CUDA_CALL_RE = re.compile(
    r"\b(cudaEventRecord|cudaStreamWaitEvent|cudaGraphLaunch|cudaGraphInstantiate\w*"
    r"|cudaLaunchHostFunc|cublasLtMatmul)\s*\("
)
NULL_STREAM_ARG_RE = re.compile(
    r"^(?:nullptr|NULL|0(?:u|ul|ull|l|ll)?|cudaStreamDefault"
    r"|(?:static_cast|reinterpret_cast)\s*<\s*cudaStream_t\s*>\s*\(\s*(?:nullptr|NULL|0)\s*\))$",
    re.IGNORECASE,
)
HOT_EVENT_SYNC_RE = re.compile(r"\bcudaEventSynchronize\s*\(")
HOT_DOT_SYNC_RE = re.compile(r"(?<!\.)\.\s*sync(?:_nothrow|_noexcept)?\s*\(")
PDL_WAIT_RE = re.compile(r"\bpdl_wait(?:_fenced)?\s*\(|griddepcontrol\.wait\b")
PDL_LAUNCH_RE = re.compile(
    r"\b(pdl_launch|pdl_launch_safe|launch_pdl|pdl_cluster_launch|launch_dense)\s*\("
)
PDL_LAUNCH_SPECS: dict[str, tuple[int, int]] = {
    "launch_pdl": (5, 4),
    "pdl_launch": (6, 5),
    "pdl_launch_safe": (6, 5),
    "pdl_cluster_launch": (7, 6),
    "launch_dense": (8, 6),
}
PDL_NONCOHERENT_LDG_RE = re.compile(r"\b(__ldg|load_ro_(?:f32|i32|u32|u4))\s*\(")
DSMEM_STORE_RE = re.compile(r"\bst\.(?:async\.)?shared::cluster\b")
CLUSTER_ARRIVE_RELAXED_RE = re.compile(r"\bbarrier\.cluster\.arrive\.relaxed\b")
SPLITK_RELAXED_DONE_RE = re.compile(
    r"\batomicAdd\s*\(\s*[^,;\n)]*\b(?:done|split_done|done_ctas)\b"
)
SYS_RELEASE_RE = re.compile(
    r"\b__threadfence_system\s*\(|\bst\.release\.sys\b|\bfence(?:\.sc|\.acq_rel)?\.sys\b|\batom\.[^\s;\"']*\.sys\b"
)
SYS_ACQUIRE_RE = re.compile(
    r"\bld\.acquire\.sys\b|\bfence(?:\.sc|\.acq_rel)?\.sys\b|\batom\.[^\s;\"']*\.sys\b"
)
SYS_WEAK_LOAD_RE = re.compile(
    r"\b(__ldcv|__ldcg|__ldg)\s*\(|\bld\.global\.(?:cv|cg|ca)\b"
)
HOST_MAPPED_NAME_RE = re.compile(
    r"(?:^|_)(?:host|mapped|bell|doorbell|mailbox|pinned)(?:$|_)", re.IGNORECASE
)
SYS_ADDR_MEMBER_RE = re.compile(
    r"&\s*([A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*)\s*->\s*[A-Za-z_]\w*"
)
PTR_ALIAS_DECL_RE = re.compile(
    r"\b(?:const\s+)?(?:volatile\s+)?[A-Za-z_][\w:<>]*\s*\*\s*(?:__restrict__\s+)?([A-Za-z_]\w*)\s*=\s*([^;]+);"
)
PLAIN_PTR_STORE_RE = re.compile(
    r"(?:"
    r"(?P<arrow>[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*)\s*->\s*[A-Za-z_]\w*"
    r"|(?P<subexpr>[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*)\s*\[[^\]\n;]+\]"
    r"|\*\s*(?P<deref>[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*)"
    r")\s*(?:[+\-*/%&|^]|<<|>>)?=(?!=)"
)
TOK_ID_LOAD_RE = re.compile(
    r"\b(tok\w*)\s*=\s*[^;\n]*(?:\btokens\b|\btoken_ids\b|\bdev_tokens\b|\bids\b)"
)
LOCAL_KERNEL_ALIAS_RE = re.compile(
    r"\b(?:constexpr\s+)?(?:const\s+)?auto\s+([A-Za-z_]\w*)\s*=\s*&?\s*([A-Za-z_][\w:]*)"
)
CUDA_QUAL_RE = re.compile(r"\b(__global__|__device__)\b")
COMMENT_OR_STR_RE = re.compile(r'"(?:\\.|[^"\\])*"|(?<![0-9A-Fa-f])\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/')
CALL_IDENT_RE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>\s*)?\(")
CUDA_SIG_SKIP = frozenset(
    {
        "__launch_bounds__",
        "alignas",
        "decltype",
        "noexcept",
        "requires",
        "__attribute__",
        "if",
        "for",
        "while",
        "switch",
        "sizeof",
        "static_assert",
        "operator",
        "return",
    }
)
RAW_HOST_PIN_RE = re.compile(r"\b(cudaHostAlloc|cudaMallocHost)\s*\(")
RAW_MEMCPY_BATCH_RE = re.compile(r"\bcudaMemcpyBatchAsync\s*\(")
RAW_MEM_GET_INFO_RE = re.compile(r"\b(cudaMemGetInfo|cuMemGetInfo)\s*\(")
RAW_DEVICE_VRAM_INFO_RE = re.compile(r"\b((?:try_)?device_vram_info|cudaMemGetInfo|cuMemGetInfo)\s*\(")
RAW_RAM_AVAIL_RE = re.compile(r"\bos::(ram_available_bytes|host_capacity)\s*\(")
RAW_HOST_MEM_INFO_RE = re.compile(r"\bos::(host_mem_info)\s*\(")
ARENA_ASSIGN_RE = re.compile(r"(?<![=!<>])=\s*(?:(?:seppia::)?cuda::)?Arena\s*([({])")
STORAGE_DEVBUF_ASSIGN_RE = re.compile(
    r"\bstorage_\s*=\s*(?:(?:seppia::)?cuda::)?DeviceBuffer\s*([({])"
)
VOID_DISCARD_GUARD_RE = re.compile(
    r"(?:\(\s*void\s*\)|static_cast\s*<\s*void\s*>)\s*\(?\s*"
    r"(?:(?:[A-Za-z_]\w*::)*(?:reclaim_vram|grow_arena|Ledger::Budget|PrefillGuard)\b"
    r"|(?:[A-Za-z_]\w*(?:\.|->))+begin_prefill\b)"
)
BARE_DISCARD_GUARD_RE = re.compile(
    r"(?:^|[;{}])\s*(?:"
    r"(?:[A-Za-z_]\w*::)*(?:reclaim_vram|grow_arena)\s*\("
    r"|(?:[A-Za-z_]\w*::)*Ledger::Budget\s*[({]"
    r"|(?:[A-Za-z_]\w*::)*PrefillGuard\s*[({]"
    r"|(?:[A-Za-z_]\w*(?:\.|->))*begin_prefill\s*\("
    r")"
)
VRAM_LOAN_DEF_RE = re.compile(r"\b(?:class|struct)\s+(?:\[\[[^\]]*\]\]\s*)*VramLoan\b[^{;]*\{")
IF_CONSTEXPR_WIN_RE = re.compile(r"\bif\s+constexpr\s*\([^;{}]*\bos::k_is_windows\b")
WDDM_ASSIGN_WIN_RE = re.compile(
    r"(?:\.|->|\b)(?:is_wddm|wddm|vmm_ram_parking|allow_vmm_parking|can_park_vmm|enable_vmm_parking)"
    r"\s*=\s*(?:!?\s*)?os::k_is_windows\b"
)
VMM_STEP_WIN_RE = re.compile(r"\bchoose_vmm_grow_step_bytes\s*\([^;{}]*\bos::k_is_windows\b")
SEPPIA_CHECK_CALL_RE = re.compile(r"\bSEPPIA_CHECK\s*\(")
HOST_MEM_COND_RE = re.compile(
    r"\b(?:try_pin|try_map|try_pin_sliced|has_ram_headroom|ram_available_bytes"
    r"|available_ram_above_floor|HostTableUvaSlices::try_create)\s*\("
)
HOST_PIN_ALLOC_CALL_RE = re.compile(
    r"\b(?:try_pin|try_map|try_pin_sliced|HostTableUvaSlices::try_create)\s*\("
)
HOST_MEM_MSG_RE = re.compile(
    r"failed to (?:pin|allocate host pinned)|cannot pin|unable to pin"
    r"|insufficient (?:host ram|pinned)|host (?:ram|pin) (?:exhausted|unavailable|budget)",
    re.IGNORECASE,
)
CATCH_EXHAUSTED_RE = re.compile(r"\bcatch\s*\([^)]*\bExhausted\b[^)]*\)\s*\{")
ON_EXHAUSTED_FN_RE = re.compile(
    r"(?:\b(?:void|auto)\s+on_exhausted\s*\([^;{]*\{|\bon_exhausted\s*=\s*\[[^\]]*\][^{;]*\{)"
)
RETRY_ON_PRESSURE_RE = re.compile(r"\bretry_on_pressure\s*\(")
ZERO_ARG_VERIFY_RE = re.compile(r"(?:\.|->)\s*verify\s*\(\s*\)")
ZERO_SHORTFALL_COLLAPSE_RE = re.compile(
    r"\bshortfall_bytes\s*\.\s*value_or\s*\(\s*(?:0(?:u|ul|ull|l|ll)?|std::size_t\s*[({]\s*0\s*[)}])\s*\)",
    re.IGNORECASE,
)
AVAIL_VRAM_FLOOR_RE = re.compile(
    r"\b(try_available_vram_above_floor|available_vram_above_floor)\s*\("
)
LITERAL_ZERO_RE = re.compile(
    r"^(?:0(?:u|ul|ull|l|ll)?|std::size_t\s*[({]\s*0(?:u|ul|ull|l|ll)?\s*[)}])$",
    re.IGNORECASE,
)
CLASS_INHERIT_RE = re.compile(
    r"\b(?:class|struct)\s+(?:\[\[[^\]]*\]\]\s*)*([A-Za-z_]\w*)\s*(?:final\s*)?:\s*([^{;]+)\{"
)
CLEAR_CACHES_OVERRIDE_RE = re.compile(
    r"\bclear_caches\s*\(\s*\)\s*(?:noexcept\s*)?(?:override|final)\b"
)
PURE_VIRTUAL_RE = re.compile(r"\)\s*(?:const\s*)?(?:noexcept\s*)?=\s*0\s*;")
GRAPH_CACHE_DECL_RE = re.compile(r"\b(?:Basic)?GraphCache\s*<")
STD_VECTOR_DECL_RE = re.compile(r"\bstd::vector\s*<")
GRAPH_RESET_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\.\s*reset\s*\(\s*\)")
CANONICAL_GRAPH_CACHE_NAMES = frozenset(
    {"step_graphs_", "batch_graphs_", "draft_graphs_", "batch_draft_graphs_", "batch_commit_graphs_"}
)
FATAL_CUDA_CODE_FN_RE = re.compile(r"\bbool\s+is_fatal_cuda_error_code\s*\([^)]*\)[^{;]*\{")
FATAL_CUDA_ERR_FN_RE = re.compile(r"\bbool\s+is_fatal_error\s*\([^)]*\)[^{;]*\{")
STICKY_CUDA_ERR_RE = re.compile(r"(?:!=\s*cudaSuccess\b|\bcudaSuccess\s*!=)")
LT_HEURISTIC_RE = re.compile(r"\bcublasLtMatmulAlgoGetHeuristic\s*\(")
HOT_GETENV_RE = re.compile(r"\b(?:std::)?getenv\s*\(")
SERVE_ENV_LEAK_RE = re.compile(
    r"(?:\b(?:std::)?(?:getenv|secure_getenv|_wgetenv|_dupenv_s|_wdupenv_s)\s*\("
    r"|\bGetEnvironment(?:Variable[AW]?|Strings[AW]?)\s*\("
    r"|\b(?:_?_?environ)\b"
    r"|\bos::(?:env_var|has_env|set_env|unset_env)\s*\("
    r"|\b(?:seppia::)?env::[A-Za-z_]\w*\s*\()"
)
STATIC_DEV_MAILBOX_RE = re.compile(
    r"(?:\bstatic\s+(?:void|char|int|unsigned|float|double|std::(?:byte|u?int\d+_t)|__nv_bfloat16|__half)\s*\*\s*(?:d_|dev_)\w*"
    r"|\bstatic\s+__device__\s+(?!const\b|constexpr\b|__constant__\b|__forceinline__|__noinline__)"
    r"|\b__device__\s+static\s+(?!const\b|constexpr\b|__constant__\b|__forceinline__|__noinline__)"
    r"|\b__device__\s+(?!const\b|constexpr\b|__constant__\b|inline\b|__forceinline__\b|__noinline__\b|__host__\b)(?:alignas\s*\([^)]*\)\s*)?[^(;]*\[)"
)
CUDA_RAII_TYPE_RE = (
    r"(?:(?:seppia::)?cuda::)?(?:(?:DeviceBuffer|Arena|Heap|PinnedHost|MappedHost|OwnedStream|Event|Graph)\b"
    r"|(?:PinnedRing|DmaSlot|Doorbell|DoorbellScope)\b(?:\s*<[^;{}<>]+>)?)"
)
CUDA_RAII_WRAPPED_TYPE_RE = (
    rf"(?:std::(?:array|vector|unique_ptr|optional)\s*<[^;{{}}]*\b{CUDA_RAII_TYPE_RE}[^;{{}}]*>"
    rf"|\b{CUDA_RAII_TYPE_RE})"
)
STATIC_GPU_BUFFER_RE = re.compile(
    rf"\b(?:static|thread_local)\s+(?:inline\s+)?(?:const\s+)?{CUDA_RAII_WRAPPED_TYPE_RE}\s+([A-Za-z_]\w*)\b"
)
RAW_SET_DEVICE_RE = re.compile(r"\b(cudaSetDevice|cuCtxSetCurrent|cuCtxPushCurrent)\s*\(")
RAW_SET_DEVICE_ALLOWED_FILES = {"src/cuda/check.h"}
RAW_NONOWNING_STREAM_MEMBER_RE = re.compile(
    r"\b(?:mutable\s+)?(?:(?:seppia::)?Stream|cudaStream_t)\s+(last_stream_|bound_compute_stream_?)\b"
)
RAW_DOORBELL_PROTOCOL_RE = re.compile(
    r"(?:->|\.)(?:ring_ticket|done_ticket)\b|->abort\b(?!\s*\()|\bwindow_active\s*\.\s*store\s*\("
)
RAW_DOORBELL_ALLOWED_FILES = {"src/cuda/doorbell.h", "src/kernels/moe/spill_ring.cu"}
UNCONDITIONAL_304_EXHAUSTED_RE = re.compile(
    r"\bcase\s+304\s*:\s*return\s+(?:PinStatus|VmmErrorKind)::exhausted\s*;"
)
CHECK_DRIVER_RUNTIME_ERR_RE = re.compile(
    r"\bvoid\s+check_driver\s*\([^)]*CUresult[^)]*\)[^{]*\{[^}]*\bthrow\s+std::runtime_error\s*\(",
    re.DOTALL,
)
LOCAL_STREAM_DRAIN_DUP_RE = re.compile(r"\b(?:struct|class)\s+StreamDrain\b")
HAND_ROLLED_PINNED_RING_RE = re.compile(
    r"\bstd::array\s*<\s*(?:(?:seppia::)?cuda::)?PinnedHost\s*,"
)
UNSCOPED_LEDGER_VERIFY_DIRS = ("src/cuda/vmm.cpp", "src/models/", "src/nn/", "src/kernels/")
UNSCOPED_LEDGER_VERIFY_CALL_RE = re.compile(
    r"\b(?:memory_ledger\s*\(\s*\)|ledger)\s*\.\s*verify\s*\(\s*\)"
)
NOEXCEPT_DEVICE_GUARD_DEF_RE = re.compile(
    r"(?:~[A-Za-z_]\w*\s*\(\s*\)|\b(?:reset|teardown|release|drop)\s*\([^)]*\))\s*(?:const\s*)?noexcept\s*\{"
)
THROWING_DEVICE_GUARD_RE = re.compile(r"\b(?:(?:seppia::)?cuda::)?DeviceGuard\s+[A-Za-z_]\w*\s*[({]")
NAMESPACE_GPU_BUFFER_RE = re.compile(
    rf"^\s*(?:inline\s+)?(?:const\s+)?{CUDA_RAII_WRAPPED_TYPE_RE}\s+([A-Za-z_]\w*)\s*(?:[={{;\[]|\([^;{{}}]*\)\s*;)"
)
FN_SIG_TAIL_RE = re.compile(r"^\s*\([^;{}]*\)\s*(?:const\b|noexcept\b|override\b|final\b|->|\{)")
UNBOUNDED_PIN_RE = re.compile(
    r"(?:\b(?:PinnedHost|MappedHost)(?:\s+\w+)?\s*[({](?!\s*[)}])"
    r"|\bmake_unique\s*<\s*(?:[\w:]+::)?(?:PinnedHost|MappedHost)\s*>\s*[({](?!\s*[)}])"
    r"|\bcuda(?:HostRegister|HostAlloc|MallocHost)\s*\()"
)
ZERO_HEADROOM_CALL_RE = re.compile(
    r"\b(try_pin|try_map|PinnedHost(?:\s+[A-Za-z_]\w*)?|make_unique\s*<\s*(?:[\w:]+::)?PinnedHost\s*>)\s*\("
)
WIN32_NARROW_IO_RE = re.compile(r"(?:(?:\bstd::|(?<!\w)::)\s*fopen\s*\(|\b(?:std::filesystem|fs)::rename\s*\()")
OPT_DATA_MEMCPY_RE = re.compile(
    r"\b(?:std::memcpy|memcpy|cudaMemcpy(?:Async)?)\s*\([^;\n]*"
    r"\b([A-Za-z_]\w*)(?:\.value\s*\(\s*\)\s*\.\s*data|->\s*data)\s*\(\s*\)"
)

LAYER_INCLUDE_LEAK_RE = {
    "core": re.compile(r'#\s*include\s*["<](?:cuda/|mem/|weights/|kernels/|lora/|nn/|models/|engine/|serve/|cli/|text/)'),
    "mem": re.compile(r'#\s*include\s*["<](?:cuda/|weights/|kernels/|lora/|nn/|models/|engine/|serve/|cli/|text/)'),
    "cuda": re.compile(r'#\s*include\s*["<](?:weights/|kernels/|lora/|nn/|models/|engine/|serve/|cli/|text/)'),
    "weights": re.compile(r'#\s*include\s*["<](?:lora/|nn/|models/|engine/|serve/|cli/|text/)'),
    "kernels": re.compile(r'#\s*include\s*["<](?:lora/|nn/|models/|engine/|serve/|cli/|text/)'),
    "lora": re.compile(r'#\s*include\s*["<](?:nn/|models/|engine/|serve/|cli/|text/)'),
    "nn": re.compile(r'#\s*include\s*["<](?:models/|engine/|serve/|cli/|text/)'),
    "text": re.compile(r'#\s*include\s*["<](?:kernels/|lora/|nn/|models/|engine/|serve/|cli/)'),
    "common": re.compile(r'#\s*include\s*["<](?:models/(?!common/)|engine/|serve/|cli/)'),
}
SPEC_UPWARD_INCLUDE_RE = re.compile(r'#\s*include\s*["<](?:models/|engine/|serve/|cli/)')
CUDA_ML_INCLUDE_RE = re.compile(
    r'#\s*include\s*["<](?:nn/|weights/|models/|spec/|lora/|moe/|text/|vision/)'
)
CUDA_ML_SYMBOL_RE = re.compile(r"\b(?:StepKey|ModelConfig|QuantFormat|nn::|weights::|models::)\b")
STD_FUNCTION_RE = re.compile(r"\bstd::function\b")
STD_FUNCTION_ZERO_DIRS: tuple[str, ...] = (
    "src/cuda/",
    "src/kernels/",
    "src/nn/",
    "src/mem/",
    "src/models/",
    "src/spec/",
    "src/text/",
    "src/engine/",
    "src/lora/",
    "src/moe/",
    "src/vision/",
    "src/weights/",
)
STD_FUNCTION_INCLUDE_ALLOWLIST: dict[str, int] = {
    "include/seppia/function_ref.h": 1,
    "include/seppia/tier.h": 2,
}
STD_FUNCTION_SRC_BUDGET = 9
PUBLIC_HEADER_THROW_RE = re.compile(r"\bthrow\b")
PUBLIC_HEADER_THROW_ALLOWLIST: dict[str, int] = {
    "include/seppia/kv.h": 1,
    "include/seppia/tier.h": 1,
}
CAPTURE_MODE_EXCHANGE_RE = re.compile(r"\bcudaThreadExchangeStreamCaptureMode\s*\(")
CAPTURE_MODE_ALLOWED_FILES: frozenset[str] = frozenset({"src/cuda/stream.h"})
_BASE_MODEL_LEAK_FAMILIES: tuple[str, ...] = (
    "inkling", "qwen", "dspark", "llama", "deepseek", "minimax", "nemochonk", "mistral",
)


def build_model_leak_regexes(
    root: Path | None = None,
) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    fams = list(_BASE_MODEL_LEAK_FAMILIES)
    if root is not None:
        cm = root / "CMakeLists.txt"
        if cm.is_file():
            try:
                for fam in _gate_contract.parse_runtime_families(cm):
                    if fam not in fams and not any(fam.startswith(b) for b in (*fams, "gemma", "muse")):
                        fams.append(fam)
            except RuntimeError:
                pass
    pred_alts = "|".join(f"{re.escape(f)}\\w*" for f in (*fams, "gemma", "muse"))
    name_alts = "|".join(f"{re.escape(f)}\\w*" for f in fams)
    pred_re = re.compile(rf"\b(?:is|has)_(?:{pred_alts})\s*(?:\(|=)", re.IGNORECASE)
    name_re = re.compile(
        rf"(?<![A-Za-z0-9])({name_alts}|gemma(?:[0-9_]\w*)?|muse(?:[0-9_]\w*)?|"
        r"unused_200054|content_model_end_sampling|content_invoke_tool\w*"
        r")(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    text_alts = "|".join(
        f"{re.escape(f)}\\w*" for f in [x for x in fams if x != "qwen"] + ["qwen4"]
    )
    text_re = re.compile(
        rf"(?<![A-Za-z0-9])({text_alts}|gemma(?:[0-9_]\w*)?|muse(?:[0-9_]\w*)?|"
        r"unused_200054|content_model_end_sampling|content_invoke_tool\w*|"
        r"message_model|message_user|message_system|message_tool|end_message|"
        r"im_start|im_end|image_pad|\[TOOL_CALLS\]|\[CALL_ID\]|\[ARGS\]"
        r")(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    return pred_re, name_re, text_re


MODEL_PRED_LEAK_RE, MODEL_NAME_LEAK_RE, TEXT_MODEL_NAME_LEAK_RE = build_model_leak_regexes(ROOT)

MODEL_HOT_BASENAMES = frozenset(
    {"forward.cpp", "batch.cpp", "spec.cpp", "mtp.cpp", "mtp_slots.cpp", "slots.cpp", "decode.cpp", "prefill.cpp"}
)
MODEL_SUBDIR_HOT_DIRS = frozenset({"mtp", "dspark"})
MODEL_SUBDIR_HOT_BASENAMES = frozenset({"forward.cpp", "slots.cpp"})
SETUP_FN_PREFIX_RE = re.compile(
    r"^(?:init_|allocate_|alloc_|ensure_|load_|upload_|reserve_|create_|setup_|build_|prepare_|warm_|make_)"
)
EAGER_FN_NAME_RE = re.compile(r"(?:^|::)(?:~|run_step_eager\b|.*_eager\b)")
MEMCPY_ASYNC_RE = re.compile(r"\bcudaMemcpyAsync\s*\(")
DEVICE_BUF_ALLOC_RE = re.compile(
    r"\b(?:cuda::)?DeviceBuffer\s*(?:([A-Za-z_]\w*)\s*)?([({])"
)
STACK_CONTAINER_DECL_RE = re.compile(
    r"\bstd::(?:array|vector)\s*<[^;{}]+>\s+(?:const\s+)?([A-Za-z_]\w*)\b"
)
STACK_SCALAR_OR_REF_DECL_RE = re.compile(
    r"(?:^|[;{}])\s*(?:const\s+)?(?:std::)?[A-Za-z_][\w:]*(?:\s*([&*])\s*|\s+)"
    r"(?:const\s+)?([A-Za-z_]\w*)\s*(?:=([^;{}]*)|[({;])"
)
L2_PERSIST_MEMBER_RE = re.compile(r"\b(?:cuda::)?L2PersistPartition\s+([A-Za-z_]\w*)\s*(?:\{\s*\})?\s*;")
L2_PERSIST_CTOR_RE = re.compile(r"\b(?:cuda::)?L2PersistPartition\s*\(\s*[^)\s]")
L2_APPLY_WINDOW_RE = re.compile(r"\bapply_l2_access_window\s*\(")
SILENT_GRAPHS_OFF_RE = re.compile(
    r"\bgraphs_enabled_\s*=\s*(?:false\b|[^;\n]*\?[^:;\n]*:\s*false\b)"
)
SILENT_MEGA_OFF_RE = re.compile(r"\b(?:solo_drafter_mega|use_mega)\s*=\s*false\b")
SILENT_DEVICE_DRAFTS_OFF_RE = re.compile(
    r"(?:\.\s*supports_device_drafts\s*=\s*false\b|bool\s+supports_device_drafts\s*\([^)]*\)[^{;]*\{\s*return\s+false\s*;\s*\})"
)
GRAPH_TELEMETRY_TOKENS = (
    "perf::state().note",
    "record_mega_graph",
    "record_batch_tree",
    "record_wide_suffix",
    "record_off",
    "decode_graph.hit",
    "spec_graph.hit",
    "mega_graph.hit",
    "batch_tree.hit",
    "l2_persist.hit",
)
PINNED_REF_HINT_RE = re.compile(r"\b(?:pinned|stage_\w*|in_host|out_host|host_buf|step_io)\b", re.IGNORECASE)
SET_SLOT_PAGES_OVERRIDE_RE = re.compile(r"\bset_slot_pages\s*\([^)]*\)\s*override\b")
COPY_KV_PAGES_OVERRIDE_RE = re.compile(r"\bcopy_kv_pages\s*\([^)]*\)\s*override\b")
GRAPH_FALLBACK_CHECK_RE = re.compile(r"\bGraphReplay::fallback\b")
REGISTER_FACTORY_RE = re.compile(r"\bregister_factory\s*\(")
INIT_PERF_GATES_CALL_RE = re.compile(r"\binit_perf_gates\s*\(")
L2_HINTS_HIT_RE = re.compile(r"\bl2_hints\s*\.\s*hit\s*\(")
PREFILL_GEMM_PIN_HIT_RE = re.compile(r"\bprefill_gemm_pin\s*\.\s*hit\s*\(")
MOE_MMA_HIT_RE = re.compile(r"\bmoe_mma\s*\.\s*hit\s*\(")

NEG_CAP_TERM_RE = re.compile(
    r"!\s*(?:"
    r"(?:[A-Za-z_]\w*(?:\s*\(\s*\))?\s*(?:\.|->)\s*)*(?:has_(?:fp8|block_scaled_mma|clusters|pdl)|block_scaled_mma)\b"
    r"|(?:[A-Za-z_]\w*::)*supports_block_gemm_120a\s*\("
    r"|(?:[A-Za-z_]\w*::)*wgemm_(?:nvfp4|mxfp4|mxfp4_w4a8|mxfp8_120a|fp8)_supported\s*\("
    r")"
)
FAST_PATH_PRED_RE = re.compile(
    r"\b(?:supports_\w+|wgemm_\w+_supported|can_(?:prefill|w8a8|native|gemv|prepare)\w*)\s*\("
)
EARLY_REJECT_BODY_RE = re.compile(
    r"^\s*(?:\{\s*)?(?:return\s*(?:false|0|nullptr|std::nullopt|\{\s*\})?\s*;|continue\s*;|break\s*;|throw\b)"
)
BOOL_DECL_STMT_RE = re.compile(r"\b(?:const\s+)?bool\s+[A-Za-z_]\w*\s*=\s*([^;{}]+);")
IF_KW_RE = re.compile(r"\bif\s*\(")
RAW_SM_DISPATCH_RE = re.compile(
    r"\b(?:[A-Za-z_]\w*(?:\s*\(\s*\))?\s*(?:\.|->)\s*)*(?:"
    r"(?:cc(?:\s*\(\s*\))?|[A-Za-z_]\w*device_cc\s*\([^)]*\))\s*(?:==|!=)\s*(?:86|89|120|121)\b"
    r"|(?:cc(?:\s*\(\s*\))?|[A-Za-z_]\w*device_cc\s*\([^)]*\))\s*(?:>=|>|<=|<)\s*(?:120|121)\b"
    r"|cc_major\s*(?:>=|>|==|!=)\s*(?:12|13)\b"
    r")"
)
TERNARY_BF16_SHORTCIRCUIT_RE = re.compile(
    r"\breturn\b[^;{}]*\?[^;{}]*(?:\b(?:bf16|bf16_dequant)\b[^;{}]*:|:\s*[^;{}]*\b(?:bf16|bf16_dequant)\b)[^;{}]*;"
)
RAW_MOE_CHUNK_LIMIT_RE = re.compile(
    r"(?:\bkernels::moe::(k_max_decode_m)\b|"
    r"\b(k_mxfp4_max_decode_m|k_mxfp4_max_slots|k_nvfp4_max_decode_m|"
    r"k_s8tc_max_decode_m|k_down_tiles)\b)"
)
PACK_Q4_0_CALL_RE = re.compile(r"\bpack_dense_to_q4_0\s*\(")
REPACK_S8TC_CALL_RE = re.compile(r"\brepack_to_s8tc\s*\(")
SPLIT_Q8_0_CALL_RE = re.compile(r"\bsplit_q8_0\s*\(")
UNCHUNKED_STAGE_ARG_RE = re.compile(r"\b(?:temp_stage|raw_tmp|raw_stage|q8_tmp)\b")
LOCAL_GPU_TMP_ALLOC_RE = re.compile(r"\b(?:cuda::)?(?:DeviceBuffer|Arena)\s+[A-Za-z_]\w*\s*[({]")
PP_IF_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")


class Finding(NamedTuple):
    file: str
    line: int
    rule: str
    message: str


class CudaFunc(NamedTuple):
    kind: str
    name: str
    start_line: int
    end_line: int
    body_start: int
    body_end: int
    direct_wait: bool
    callees: frozenset[str]


def strip_comments_and_mask(text: str) -> tuple[str, str]:
    """Return (comment_free, masked_strings) preserving 1:1 line numbers and offsets."""
    cf_parts: list[str] = []
    mk_parts: list[str] = []
    pos = 0
    for m in COMMENT_OR_STR_RE.finditer(text):
        if m.start() > pos:
            chunk = text[pos : m.start()]
            cf_parts.append(chunk)
            mk_parts.append(chunk)
        tok = m.group(0)
        if tok.startswith("//"):
            pass
        elif tok.startswith("/*"):
            nls = "\n" * tok.count("\n")
            cf_parts.append(nls)
            mk_parts.append(nls)
        else:
            cf_parts.append(tok)
            mk_parts.append("".join("\n" if ch == "\n" else " " for ch in tok))
        pos = m.end()
    if pos < len(text):
        tail = text[pos:]
        cf_parts.append(tail)
        mk_parts.append(tail)
    return "".join(cf_parts), "".join(mk_parts)


def _skip_balanced(s: str, i: int, open_ch: str, close_ch: str) -> int:
    depth = 1
    i += 1
    n = len(s)
    while i < n and depth > 0:
        ch = s[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
        i += 1
    return i


_PP_IF_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
_PP_ELIF_ELSE_RE = re.compile(r"^\s*#\s*(?:elif|else)\b")
_PP_ENDIF_RE = re.compile(r"^\s*#\s*endif\b")


def _mask_pp_imbalanced_alt_branches(masked: str) -> str:
    """Mask #elif/#else branches only when the matching #if branch has unbalanced braces (e.g. duplicated function headers)."""
    lines = masked.splitlines(keepends=True)
    stack: list[list[list[int]]] = []
    mask_lines: set[int] = set()
    for idx, line in enumerate(lines):
        if _PP_IF_RE.match(line):
            stack.append([[idx]])
        elif _PP_ELIF_ELSE_RE.match(line):
            if stack:
                stack[-1].append([idx])
        elif _PP_ENDIF_RE.match(line):
            if stack:
                branches = stack.pop()
                if len(branches) >= 2:
                    first_txt = "".join(lines[i] for i in branches[0])
                    if first_txt.count("{") != first_txt.count("}"):
                        for alt in branches[1:]:
                            mask_lines.update(alt)
        elif stack:
            stack[-1][-1].append(idx)
    if not mask_lines:
        return masked
    out: list[str] = []
    for idx, line in enumerate(lines):
        if idx in mask_lines:
            out.append("".join(ch if ch in "\r\n" else " " for ch in line))
        else:
            out.append(line)
    return "".join(out)


def index_cuda_functions(comment_free: str, masked: str) -> list[CudaFunc]:
    """Parse __global__ and __device__ function bodies for PDL wait & device-scope checks."""
    masked = _mask_pp_imbalanced_alt_branches(masked)
    funcs: list[CudaFunc] = []
    n = len(masked)
    cursor = 0
    for m in CUDA_QUAL_RE.finditer(masked):
        if m.start() < cursor:
            continue
        kind = m.group(1)
        i = m.end()
        func_name: str | None = None
        last_ident: str | None = None
        body_start = -1
        while i < n:
            ch = masked[i]
            if ch in ";=":
                break
            if ch == "{":
                if func_name:
                    body_start = i
                break
            if ch == "(":
                if last_ident in ("__launch_bounds__", "alignas", "decltype", "noexcept", "requires", "__attribute__"):
                    i = _skip_balanced(masked, i, "(", ")")
                    last_ident = None
                    continue
                if last_ident and last_ident not in CUDA_SIG_SKIP:
                    func_name = last_ident
                i = _skip_balanced(masked, i, "(", ")")
                last_ident = None
                continue
            if ch == "<":
                i = _skip_balanced(masked, i, "<", ">")
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n and (masked[j].isalnum() or masked[j] == "_"):
                    j += 1
                ident = masked[i:j]
                if ident in ("__global__", "__device__") and ident == "__global__":
                    kind = "__global__"
                elif ident not in ("__host__", "__forceinline__", "__noinline__", "const", "constexpr", "inline", "static", "volatile"):
                    last_ident = ident
                i = j
                continue
            i += 1
        if body_start < 0 or not func_name:
            continue
        body_end = _skip_balanced(masked, body_start, "{", "}")
        start_line = masked.count("\n", 0, body_start) + 1
        end_line = masked.count("\n", 0, body_end) + 1
        body_cf = comment_free[body_start:body_end]
        body_mk = masked[body_start:body_end]
        direct_wait = bool(PDL_WAIT_RE.search(body_cf))
        callees = frozenset(cm.group(1) for cm in CALL_IDENT_RE.finditer(body_mk) if cm.group(1) not in CUDA_SIG_SKIP)
        funcs.append(
            CudaFunc(kind, func_name, start_line, end_line, body_start, body_end, direct_wait, callees)
        )
        cursor = body_end
    return funcs


def parse_pdl_launch_calls(masked: str) -> list[tuple[str, int, int, list[str]]]:
    """Return (callee, start_line, end_line, args) for each PDL-capable launch call."""
    calls: list[tuple[str, int, int, list[str]]] = []
    n = len(masked)
    for m in PDL_LAUNCH_RE.finditer(masked):
        prefix = masked[max(0, m.start() - 32) : m.start()].rstrip()
        if prefix.endswith(("cudaError_t", "void", "auto")):
            continue
        callee = m.group(1)
        min_args, _ = PDL_LAUNCH_SPECS[callee]
        i = m.end()
        paren = 1
        brace = 0
        bracket = 0
        angle = 0
        start = i
        args: list[str] = []
        while i < n and paren > 0:
            ch = masked[i]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
                if paren == 0:
                    args.append(masked[start:i].strip())
                    break
            elif ch == "{":
                brace += 1
            elif ch == "}" and brace > 0:
                brace -= 1
            elif ch == "[":
                bracket += 1
            elif ch == "]" and bracket > 0:
                bracket -= 1
            elif paren == 1 and brace == 0 and bracket == 0 and len(args) == 0:
                if ch == "<":
                    angle += 1
                elif ch == ">" and angle > 0:
                    angle -= 1
                elif ch == "," and angle == 0:
                    args.append(masked[start:i].strip())
                    start = i + 1
            elif ch == "," and paren == 1 and brace == 0 and bracket == 0:
                args.append(masked[start:i].strip())
                start = i + 1
            i += 1
        if paren == 0 and len(args) >= min_args:
            start_line = masked.count("\n", 0, m.start()) + 1
            end_line = masked.count("\n", 0, i) + 1
            calls.append((callee, start_line, end_line, args))
    return calls


def resolve_local_kernel_alias(masked_lines: list[str], start_ln: int, kname: str) -> str:
    """Resolve `auto fn = some_kernel<...>;` within the preceding 24 lines."""
    lo = max(0, start_ln - 25)
    window = "\n".join(masked_lines[lo : start_ln - 1])
    resolved = kname
    for m in LOCAL_KERNEL_ALIAS_RE.finditer(window):
        if m.group(1) == kname:
            resolved = m.group(2).rsplit("::", 1)[-1].strip()
    return resolved


def extract_kernel_name(arg0: str) -> str:
    s = arg0.lstrip("& \t\r\n")
    s = s.split("<", 1)[0].strip()
    return s.rsplit("::", 1)[-1].strip()


LAMBDA_CONSTEXPR_RE = re.compile(
    r"\bconstexpr\s+(?:[A-Za-z_][\w:<>]*\s+)+(?:const\s+)?([A-Za-z_]\w*)\s*="
)
LAMBDA_PRECEDE_OK = frozenset("(,={;:?&|!+-*/^~<>")
LAMBDA_PRECEDE_KW = frozenset({"return", "co_return", "else", "do", "case", "throw"})


def _prev_token_allows_lambda(s: str, pos: int) -> bool:
    i = pos - 1
    while i >= 0 and s[i].isspace():
        i -= 1
    if i < 0:
        return True
    ch = s[i]
    if ch in LAMBDA_PRECEDE_OK:
        return True
    if ch.isalnum() or ch == "_":
        j = i
        while j >= 0 and (s[j].isalnum() or s[j] == "_"):
            j -= 1
        return s[j + 1 : i + 1] in LAMBDA_PRECEDE_KW
    return False


def _parse_lambdas(masked: str) -> list[tuple[int, int, int, bool]]:
    """Return (cap_start, body_start, body_end, is_generic) for every lambda in masked C++/CUDA."""
    out: list[tuple[int, int, int, bool]] = []
    n = len(masked)
    i = 0
    while i < n:
        if masked[i] != "[" or not _prev_token_allows_lambda(masked, i):
            i += 1
            continue
        cap_start = i
        cap_end = _skip_balanced(masked, i, "[", "]")
        if cap_end <= cap_start + 1 or cap_end > n:
            i += 1
            continue
        if cap_start + 1 < n and masked[cap_start + 1] == "[":
            i = cap_end
            continue
        j = cap_end
        while j < n and masked[j].isspace():
            j += 1
        is_generic = False
        if j < n and masked[j] == "<":
            is_generic = True
            j = _skip_balanced(masked, j, "<", ">")
            while j < n and masked[j].isspace():
                j += 1
        if j < n and masked[j] == "(":
            p_end = _skip_balanced(masked, j, "(", ")")
            params = masked[j + 1 : max(j + 1, p_end - 1)]
            if re.search(r"\bauto\b", params):
                is_generic = True
            j = p_end
        while j < n and masked[j] not in "{;":
            if masked[j] == "(":
                j = _skip_balanced(masked, j, "(", ")")
                continue
            if masked[j] == "-" and j + 1 < n and masked[j + 1] == ">":
                j += 2
                continue
            if masked[j] in "[]})":
                break
            j += 1
        if j < n and masked[j] == "{":
            body_end = _skip_balanced(masked, j, "{", "}")
            out.append((cap_start, j, body_end, is_generic))
        i = cap_end
    return out


def find_msvc_nested_lambda_captures(
    rel: str,
    masked: str,
    raw_lines: list[str],
    device_ranges: list[tuple[int, int]] | None = None,
) -> list[Finding]:
    """Detect host-side nested lambdas inside generic lambdas referencing outer constexpr locals (MSVC C3495)."""
    lambdas = _parse_lambdas(masked)
    if len(lambdas) < 2:
        return []
    dev_spans = device_ranges or []

    def in_device_body(line_no: int) -> bool:
        return any(lo <= line_no <= hi for lo, hi in dev_spans)

    findings: list[Finding] = []
    for idx_out, (o_cap, o_start, o_end, o_generic) in enumerate(lambdas):
        if not o_generic:
            continue
        o_ln = masked.count("\n", 0, o_cap) + 1
        if in_device_body(o_ln):
            continue
        children = [
            (i_cap, i_start, i_end)
            for idx_in, (i_cap, i_start, i_end, _) in enumerate(lambdas)
            if idx_in != idx_out and o_start < i_cap and i_end <= o_end
        ]
        if not children:
            continue
        outer_chars = list(masked[o_start:o_end])
        for i_cap, _, i_end in children:
            for k in range(max(0, i_cap - o_start), min(len(outer_chars), i_end - o_start)):
                if outer_chars[k] != "\n":
                    outer_chars[k] = " "
        outer_own = "".join(outer_chars)
        outer_consts = [
            m.group(1)
            for m in LAMBDA_CONSTEXPR_RE.finditer(outer_own)
            if not m.group(1).startswith("__")
        ]
        if not outer_consts:
            continue
        for i_cap, i_start, i_end in children:
            inner_body = masked[i_start:i_end]
            inner_redeclared = {m.group(1) for m in LAMBDA_CONSTEXPR_RE.finditer(inner_body)}
            cap_ln = masked.count("\n", 0, i_cap) + 1
            for cname in outer_consts:
                if cname in inner_redeclared:
                    continue
                hit = re.search(rf"\b{re.escape(cname)}\b", inner_body)
                if not hit:
                    continue
                hit_ln = masked.count("\n", 0, i_start + hit.start()) + 1
                if is_allowed(raw_lines, hit_ln - 1) or is_allowed(raw_lines, cap_ln - 1):
                    continue
                findings.append(
                    Finding(
                        rel,
                        hit_ln,
                        "msvc-nested-lambda-capture",
                        f"nested lambda references outer generic lambda constexpr '{cname}' "
                        "(MSVC C3495 in nvcc host code); re-declare constexpr inside inner lambda "
                        "or use a function pointer",
                    )
                )
    return findings


def resolve_pdl_waits(
    funcs_by_file: dict[str, list[CudaFunc]],
) -> tuple[dict[tuple[str, str], bool], dict[str, bool]]:
    """Compute transitive pdl_wait reachability across __device__ helpers and __global__ kernels."""
    device_funcs = [fn for fns in funcs_by_file.values() for fn in fns if fn.kind == "__device__"]
    wait_helpers = {fn.name for fn in device_funcs if fn.direct_wait}
    changed = True
    while changed:
        changed = False
        for fn in device_funcs:
            if fn.name not in wait_helpers and (fn.callees & wait_helpers):
                wait_helpers.add(fn.name)
                changed = True

    by_file: dict[tuple[str, str], bool] = {}
    by_name: dict[str, bool] = {}
    for rel, fns in funcs_by_file.items():
        for fn in fns:
            if fn.kind != "__global__":
                continue
            has_wait = fn.direct_wait or bool(fn.callees & wait_helpers)
            key = (rel, fn.name)
            by_file[key] = has_wait if key not in by_file else (by_file[key] and has_wait)
            by_name[fn.name] = has_wait if fn.name not in by_name else (by_name[fn.name] and has_wait)
    return by_file, by_name


def has_zero_headroom_pin(code: str) -> bool:
    for m in ZERO_HEADROOM_CALL_RE.finditer(code):
        callee = m.group(1).strip()
        prefix = code[: m.start()].rstrip()
        if callee == "PinnedHost" and (
            prefix.endswith(("explicit", "~", "::"))
            or re.search(r"(?:^|[;{}])\s*(?:explicit\s+)?$", prefix)
        ):
            continue
        if callee.startswith("PinnedHost ") and re.search(r"\b(?:struct|class|using|return)\s*$", prefix):
            continue
        i = m.end()
        depth = 1
        args: list[str] = []
        start = i
        while i < len(code) and depth > 0:
            ch = code[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    args.append(code[start:i].strip())
            elif ch == "," and depth == 1:
                args.append(code[start:i].strip())
                start = i + 1
            i += 1
        if depth != 0:
            continue
        after_close = code[i:].lstrip()
        if callee.startswith("PinnedHost ") and (
            after_close.startswith(("{", "const", "noexcept", "->"))
            or (
                args
                and re.match(
                    r"^(?:const\s+)?(?:[\w:]+(?:<[^>]*>)?\s*[*&]?\s+)[A-Za-z_]\w*(?:\s*=.*)?$",
                    args[0],
                )
            )
        ):
            continue
        # PinnedHost(bytes) defaults headroom_bytes = 0; try_pin/try_map default to 512 MiB.
        if callee != "try_pin" and callee != "try_map":
            if len(args) == 1 and args[0] and not args[0].startswith(("const ", "PinnedHost", "std::move")):
                return True
        if len(args) >= 2 and re.fullmatch(r"0(?:u|ul|ull|l|ll)?", args[1], re.IGNORECASE):
            return True
    return False


def is_allowed(lines: list[str], idx: int) -> bool:
    if 0 <= idx < len(lines):
        if (m := ALLOW_RE.search(lines[idx])) and any(g and g.strip() for g in m.groups()):
            return True
    if idx - 1 >= 0 and lines[idx - 1].lstrip().startswith("//"):
        if (m := ALLOW_RE.search(lines[idx - 1])) and any(g and g.strip() for g in m.groups()):
            return True
    return False


def has_nearby(lines: list[str], idx: int, tokens: tuple[str, ...], window: int) -> bool:
    return any(any(t in lines[j] for t in tokens) for j in range(max(0, idx - window), min(len(lines), idx + window + 1)))


def has_sticky_clear(lines: list[str], idx: int) -> bool:
    for j in range(idx, min(len(lines), idx + 9)):
        if "cudaGetLastError" in lines[j] or "clear_nonfatal_error" in lines[j]:
            return True
    for j in range(idx, min(len(lines), idx + 3)):
        if "CUDA_CHECK(" in lines[j] or "throw " in lines[j]:
            return True
    return False


def _first_call_arg(masked: str, open_paren_pos: int) -> str:
    n = len(masked)
    i = open_paren_pos + 1
    paren = 1
    brace = bracket = angle = 0
    start = i
    while i < n and paren > 0:
        ch = masked[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
            if paren == 0:
                return masked[start:i].strip()
        elif ch == "{":
            brace += 1
        elif ch == "}" and brace > 0:
            brace -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        elif ch == "<" and paren == 1 and brace == 0 and bracket == 0:
            angle += 1
        elif ch == ">" and angle > 0 and paren == 1 and brace == 0 and bracket == 0:
            angle -= 1
        elif ch == "," and paren == 1 and brace == 0 and bracket == 0 and angle == 0:
            return masked[start:i].strip()
        i += 1
    return ""


def _is_cuda_call_checked(masked: str, call_start: int, open_paren_pos: int) -> bool:
    stmt_start = max(
        masked.rfind(";", 0, call_start),
        masked.rfind("{", 0, call_start),
        masked.rfind("}", 0, call_start),
    ) + 1
    prefix = masked[stmt_start:call_start]
    open_stack: list[int] = []
    for pos, ch in enumerate(prefix):
        if ch == "(":
            open_stack.append(pos)
        elif ch == ")" and open_stack:
            open_stack.pop()
    if open_stack:
        before_paren = prefix[: open_stack[-1]].rstrip()
        if re.search(r"\bstatic_cast\s*<\s*void\s*>$", before_paren):
            return False
        return True

    trimmed = prefix.rstrip()
    if re.search(r"(?:cudaError_t|cublasStatus_t)\s*$", trimmed):
        return True
    if re.search(r"(?:=|return|&&|\|\||!|==|!=|\?|:)\s*$", trimmed):
        return True

    call_end = _skip_balanced(masked, open_paren_pos, "(", ")")
    tail = masked[call_end:].lstrip()
    if tail.startswith(("==", "!=")):
        return True
    return False


def _collect_sys_helpers(funcs: list[CudaFunc], comment_free: str) -> tuple[set[str], set[str]]:
    """Find __device__ helpers that transitively perform .sys release or acquire operations."""
    dev_bodies: dict[str, str] = {}
    for fn in funcs:
        if fn.kind == "__device__":
            dev_bodies[fn.name] = comment_free[fn.body_start : fn.body_end]

    rel_helpers = {nm for nm, body in dev_bodies.items() if SYS_RELEASE_RE.search(body)}
    acq_helpers = {nm for nm, body in dev_bodies.items() if SYS_ACQUIRE_RE.search(body)}
    changed = True
    while changed:
        changed = False
        for nm, body in dev_bodies.items():
            if nm not in rel_helpers and any(re.search(rf"\b{re.escape(h)}\s*\(", body) for h in rel_helpers):
                rel_helpers.add(nm)
                changed = True
            if nm not in acq_helpers and any(re.search(rf"\b{re.escape(h)}\s*\(", body) for h in acq_helpers):
                acq_helpers.add(nm)
                changed = True
    return rel_helpers, acq_helpers


def _expr_is_host_mapped(expr: str, sys_bases: set[str], host_aliases: set[str]) -> bool:
    norm = re.sub(r"\s+", "", expr)
    if norm in sys_bases or norm in host_aliases:
        return True
    parts = [p for p in re.split(r"\.|->", norm) if p]
    if not parts:
        return False
    if parts[0] in host_aliases:
        return True
    return any(HOST_MAPPED_NAME_RE.search(p) for p in parts)


RAW_L2_CACHE_HINT_PTX_RE = re.compile(r"\bL2::cache_hint\b")
L2_DISCARD_RE = re.compile(r"\bdiscard\.global\.L2\b|\bdiscard_(?:range_)?128b\s*\(")
ACQ_REL_ATOMIC_RE = re.compile(
    r"\batom\.(?:add\.)?acq_rel\b|\batom_add_acq_rel_gpu_u32\s*\(|\bdiscard_after_last_cta\s*\("
)
PDL_TRIGGER_CALL_RE = re.compile(
    r"\b(?:pdl_trigger(?:_safe)?|pdl_launch_dependents)\s*\(\s*\)"
)
CROSS_CTA_BARRIER_RE = re.compile(
    r"\b(?:this_grid\s*\(\s*\)\s*\.\s*sync|cluster_wait|dsmem_mb_wait|"
    r"coop_grid_barrier|coop_barrier_wait|coop_wait_producers|barrier_wait|wait_producers|grid_barrier)\s*\("
)
SPIN_LOOP_HEAD_RE = re.compile(r"\b(?:for\s*\(\s*;\s*;\s*\)|while\s*\([^)]*\))")
ACQUIRE_POLL_RE = re.compile(
    r"\bld\.acquire\.(?:gpu|sys)\b|\b(?:ld_acquire_|bell_load_acquire_sys|gpu_load_acquire_u32)\w*\s*\("
)
HASH_INFINITE_HEAD_RE = re.compile(r"\b(?:while\s*\(\s*true\s*\)|for\s*\(\s*;\s*;\s*\))")
STATIC_CUDA_CACHE_RE = re.compile(
    r"\bstatic\s+(?:const\s+)?(?:int|unsigned|size_t|std::size_t|auto|[A-Z]\w*)\s+[A-Za-z_]\w*\s*=\s*"
    r"(?:cached_occupancy_blocks\s*\(|\[[^\]]*\]\s*(?:\(\s*\)\s*)?\{)"
)
CUDA_OCC_API_RE = re.compile(
    r"\bcudaOccupancyMaxActive(?:BlocksPerMultiprocessor|Clusters)\s*\(|\bcached_occupancy_blocks\s*\("
)
UNCLAMPED_F16_CAST_RE = re.compile(
    r"\b(bf16x2_to_f16x2|__float2half_rn|__floats2half2_rn)\s*\("
)
F16_LITERAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[fF]?$")
QUANT_INV_DIV_RE = re.compile(
    r"\b(?:127\.0f|448\.0f|7\.0f|k_qmax|k_fp8_max|k_int8_max|qmax)\s*/\s*(amax|tok_amax|h_max|max_abs)\b"
)
QUANT_INV_GUARD_RE = re.compile(
    r"\b(?:valid_quant_amax|safe_quant_scale|quant_scale_pair|k_quant_min_amax|k_min_amax)\b|1e-30f|1e-12f"
)
BARE_ROPE_APPROX_RE = re.compile(r"\b(__expf|__sincosf)\s*\(")
ROPE_FUNC_NAME_RE = re.compile(r"rope|qsa|inv_freq|yarn", re.IGNORECASE)
UNGUARDED_SOFTMAX_INV_RE = re.compile(
    r"\b(l|lr|lv|l_tot|l_sum|l_val|l_all|l_pair(?:\s*\[[^\]]+\])?|l\s*\[[^\]]+\])\s*>\s*0\.0f\s*\?\s*"
    r"(?:__fdividef\s*\(\s*1\.0f\s*,|1\.0f\s*/)"
)
SCATTERED_FORMAT_SWITCH_ALLOWED = frozenset(
    {
        "include/seppia/weights.h",
        "src/kernels/common/quant_dispatch.cuh",
    }
)
FORMAT_CASE_RE = re.compile(r"\bcase\s+(?:weights::)?(?:QuantFormat|DenseFormat|ExpertFormat)::")
DEFAULT_CONST_RET_RE = re.compile(r"\bdefault\s*:\s*return\s+(?:false|0|1|0u|1u)\s*;")
COOP_LAUNCH_ATTR_RE = re.compile(
    r"\bcudaLaunchAttributeCooperative\b|\bcudaLaunchCooperativeKernel\b|\b(?:try_)?launch_coop\s*\("
)
TRIPLE_CHEVRON_LAUNCH_RE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*<<<")


def _extract_balanced_body(s: str, pos: int) -> tuple[str, int]:
    """Extract statement or `{ ... }` block starting at or after pos."""
    n = len(s)
    i = pos
    while i < n and s[i].isspace():
        i += 1
    if i < n and s[i] == "{":
        end = _skip_balanced(s, i, "{", "}")
        return s[i:end], end
    semi = s.find(";", i)
    end = (semi + 1) if semi >= 0 else n
    return s[i:end], end


def find_c4_sync_and_numerics_hazards(
    rel: str,
    funcs: list[CudaFunc],
    comment_free: str,
    masked: str,
    raw_lines: list[str],
    all_funcs_by_file: dict[str, list[CudaFunc]] | None = None,
) -> list[Finding]:
    """Enforce C4-A (sync/PDL/L2/hash/occupancy) and C4-B (numerics/quant-switch) invariants."""
    findings: list[Finding] = []
    is_cuda = rel.endswith((".cu", ".cuh"))

    if is_cuda and rel != "src/kernels/common/l2.cuh":
        for m in RAW_L2_CACHE_HINT_PTX_RE.finditer(comment_free):
            ln = comment_free.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            findings.append(
                Finding(
                    rel,
                    ln,
                    "raw-l2-cache-hint-ptx",
                    "raw L2::cache_hint PTX outside src/kernels/common/l2.cuh; use l2::ld_*/st16/cp_async16 helpers",
                )
            )

    if rel != "src/kernels/common/sync.cuh":
        for m in STATIC_CUDA_CACHE_RE.finditer(masked):
            tail_end = _skip_balanced(masked, m.end() - 1, "{", "}") if masked[m.end() - 1] == "{" else masked.find(";", m.end())
            if tail_end < 0:
                tail_end = min(len(masked), m.end() + 400)
            snippet = masked[m.start() : tail_end]
            if not CUDA_OCC_API_RE.search(snippet):
                continue
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            findings.append(
                Finding(
                    rel,
                    ln,
                    "single-device-static-cuda-cache",
                    "single-device static CUDA occupancy cache breaks heterogeneous multi-GPU; "
                    "use sync::max_active_blocks_per_sm / max_coop_grid_blocks / max_active_clusters",
                )
            )

    if rel not in SCATTERED_FORMAT_SWITCH_ALLOWED:
        for sw_m in re.finditer(r"\bswitch\s*\(", masked):
            p_end = _skip_balanced(masked, sw_m.end() - 1, "(", ")")
            sw_body, _ = _extract_balanced_body(masked, p_end)
            if not FORMAT_CASE_RE.search(sw_body):
                continue
            if DEFAULT_CONST_RET_RE.search(sw_body):
                ln = masked.count("\n", 0, sw_m.start()) + 1
                if is_allowed(raw_lines, ln - 1):
                    continue
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "scattered-format-switch",
                        "scattered QuantFormat switch with default constant fallback; "
                        "use weights::format_spec/QuantCap or exhaustive quant_dispatch.cuh",
                    )
                )

    mk_lines = masked.splitlines()
    if rel != "src/kernels/common/numerics.cuh":
        for idx, line in enumerate(mk_lines):
            if not QUANT_INV_DIV_RE.search(line):
                continue
            if is_allowed(raw_lines, idx):
                continue
            lo = max(0, idx - 14)
            hi = min(len(mk_lines), idx + 2)
            ctx_window = "\n".join(mk_lines[lo:hi])
            if QUANT_INV_GUARD_RE.search(ctx_window) and (
                "valid_quant_amax" in ctx_window
                or "safe_quant_scale" in ctx_window
                or "quant_scale_pair" in ctx_window
                or "isfinite" in ctx_window
            ):
                continue
            findings.append(
                Finding(
                    rel,
                    idx + 1,
                    "unguarded-quant-inv-scale",
                    "quantizer inverse scale division without valid_quant_amax / safe_quant_scale "
                    "(subnormal/Inf amax yields NaN)",
                )
            )

    if not is_cuda:
        return findings

    if rel != "src/kernels/common/numerics.cuh":
        for m in UNGUARDED_SOFTMAX_INV_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            stmt_start = max(masked.rfind(";", 0, m.start()), masked.rfind("\n", 0, m.start())) + 1
            if "isfinite" in masked[stmt_start : m.end()]:
                continue
            findings.append(
                Finding(
                    rel,
                    ln,
                    "unguarded-softmax-inv",
                    "softmax inverse denominator lacks isfinite guard; use safe_inv_l()",
                )
            )

    if rel not in {"src/kernels/common/numerics.cuh", "src/kernels/common/convert.cuh"}:
        for m in UNCLAMPED_F16_CAST_RE.finditer(masked):
            callee = m.group(1)
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            args, _ = _split_call_args(masked, m.end() - 1)
            if callee != "bf16x2_to_f16x2" and args and all(F16_LITERAL_RE.fullmatch(a.strip()) for a in args):
                continue
            if callee != "bf16x2_to_f16x2" and any(
                "clamp_f16_f32" in a or "65504" in a for a in args
            ):
                continue
            findings.append(
                Finding(
                    rel,
                    ln,
                    "unclamped-f16-store",
                    f"unclamped {callee}() can overflow |x|>65504 to +-Inf/NaN; "
                    "use f32_to_f16_sat / f32x2_to_f16x2_clamped / bf16x2_to_f16x2_sat",
                )
            )

    coop_globals: set[str] = set()
    all_dev_funcs = [
        fn for fns in (all_funcs_by_file or {rel: funcs}).values() for fn in fns if fn.kind == "__device__"
    ]
    barrier_helpers = {
        fn.name
        for fn in all_dev_funcs
        if fn.name in {"barrier_wait", "wait_producers", "grid_barrier", "coop_grid_barrier", "coop_barrier_wait", "coop_wait_producers"}
    }
    for fn in funcs:
        body_cf = comment_free[fn.body_start : fn.body_end]
        body_mk = masked[fn.body_start : fn.body_end]

        if rel != "src/kernels/common/l2.cuh":
            disc_m = L2_DISCARD_RE.search(body_cf)
            if disc_m is not None:
                prefix_cf = body_cf[: disc_m.start()]
                if re.search(r"\batomicAdd\s*\(", prefix_cf) and not ACQ_REL_ATOMIC_RE.search(prefix_cf):
                    ln = masked.count("\n", 0, fn.body_start + disc_m.start()) + 1
                    if not is_allowed(raw_lines, ln - 1):
                        findings.append(
                            Finding(
                                rel,
                                ln,
                                "global-atomic-discard-order",
                                f"relaxed atomicAdd before L2 discard in {fn.name}(); "
                                "use l2::discard_after_last_cta() with atom.add.acq_rel.gpu",
                            )
                        )

        if rel != "src/kernels/common/sync.cuh":
            for lp in SPIN_LOOP_HEAD_RE.finditer(body_mk):
                loop_body, _ = _extract_balanced_body(body_mk, lp.end())
                loop_cf, _ = _extract_balanced_body(body_cf, lp.end())
                head_cf = body_cf[lp.start() : lp.end()]
                if ACQUIRE_POLL_RE.search(head_cf + loop_cf) and "clock64" not in loop_body and "bounded_spin_wait" not in loop_body:
                    ln = masked.count("\n", 0, fn.body_start + lp.start()) + 1
                    if not is_allowed(raw_lines, ln - 1):
                        findings.append(
                            Finding(
                                rel,
                                ln,
                                "unbounded-spin-wait",
                                f"unbounded acquire spin-wait loop in {fn.name}(); "
                                "use sync::bounded_spin_wait() with nanosleep + clock64() timeout",
                            )
                        )

            for hp in HASH_INFINITE_HEAD_RE.finditer(body_mk):
                hbody, _ = _extract_balanced_body(body_mk, hp.end())
                if "atomicCAS" in hbody and "0XFFFFFFFF" in hbody.upper():
                    ln = masked.count("\n", 0, fn.body_start + hp.start()) + 1
                    if not is_allowed(raw_lines, ln - 1):
                        findings.append(
                            Finding(
                                rel,
                                ln,
                                "unbounded-hash-probe",
                                f"unbounded open-addressing hash probe in {fn.name}(); "
                                "use sync::bounded_hash_insert() / bounded_hash_lookup()",
                            )
                        )

        if rel not in {"src/kernels/common/numerics.cuh", "src/kernels/common/convert.cuh"}:
            if ROPE_FUNC_NAME_RE.search(fn.name):
                for rm in BARE_ROPE_APPROX_RE.finditer(body_mk):
                    ln = masked.count("\n", 0, fn.body_start + rm.start()) + 1
                    if not is_allowed(raw_lines, ln - 1):
                        findings.append(
                            Finding(
                                rel,
                                ln,
                                "bare-rope-approx",
                                f"bare {rm.group(1)}() in RoPE/QSA function {fn.name}(); "
                                "use rope_base_inv_freq_f64 / rope_sincos_exact",
                            )
                        )

        if fn.kind != "__global__":
            continue

        bar_positions = [bm.start() for bm in CROSS_CTA_BARRIER_RE.finditer(body_mk)]
        if bar_positions or (fn.callees & barrier_helpers):
            coop_globals.add(fn.name)
        if bar_positions:
            last_bar = max(bar_positions)
            for tm in PDL_TRIGGER_CALL_RE.finditer(body_mk, 0, last_bar):
                after = body_mk[tm.end() : last_bar]
                # Allow early-exit CTA path (`if (done) { pdl_trigger(); return; }`).
                if re.match(r"^\s*;\s*return\b", after):
                    continue
                ln = masked.count("\n", 0, fn.body_start + tm.start()) + 1
                if not is_allowed(raw_lines, ln - 1):
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "pdl-trigger-before-barrier",
                            f"{tm.group(0)} before cross-CTA barrier in {fn.name}(); "
                            "trigger PDL only after final barrier and writes",
                        )
                    )

    if coop_globals and rel != "src/kernels/common/sync.cuh":
        masked_lines = masked.splitlines()
        for callee, start_ln, end_ln, args in parse_pdl_launch_calls(masked):
            if any(is_allowed(raw_lines, ln - 1) for ln in range(start_ln, end_ln + 1)):
                continue
            kname = resolve_local_kernel_alias(masked_lines, start_ln, extract_kernel_name(args[0]))
            if kname not in coop_globals:
                continue
            if callee == "launch_dense" and len(args) >= 6:
                coop_arg = args[5].strip()
                cluster_arg = args[4].strip()
                if coop_arg not in {"false", "0"} or cluster_arg not in {"1", "0"}:
                    continue
            findings.append(
                Finding(
                    rel,
                    start_ln,
                    "non-coop-cross-cta-wait",
                    f"{callee}({kname}, ...) launches cross-CTA barrier kernel without cooperative launch; "
                    "use sync::try_launch_coop / sync::launch_coop",
                )
            )
        for cm in TRIPLE_CHEVRON_LAUNCH_RE.finditer(masked):
            kname = cm.group(1)
            if kname not in coop_globals:
                continue
            ln = masked.count("\n", 0, cm.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "non-coop-cross-cta-wait",
                        f"{kname}<<<...>>> launches cross-CTA barrier kernel non-cooperatively; "
                        "use sync::try_launch_coop / sync::launch_coop",
                    )
                )

    return findings


def find_cuda_kernel_hazards(
    rel: str,
    funcs: list[CudaFunc],
    comment_free: str,
    masked: str,
    raw_lines: list[str],
) -> list[Finding]:
    """Detect cluster relaxed barriers after DSMEM stores, relaxed split-K done atomics, .sys mapped-host races, and unguarded token gathers."""
    findings: list[Finding] = []
    sys_rel_helpers, sys_acq_helpers = _collect_sys_helpers(funcs, comment_free)
    sys_rel_call_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(h) for h in sorted(sys_rel_helpers)) + r")\s*\(")
        if sys_rel_helpers
        else None
    )
    sys_acq_call_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(h) for h in sorted(sys_acq_helpers)) + r")\s*\(")
        if sys_acq_helpers
        else None
    )
    for fn in funcs:
        body_cf = comment_free[fn.body_start : fn.body_end]
        body_mk = masked[fn.body_start : fn.body_end]

        if store_m := DSMEM_STORE_RE.search(body_cf):
            for rel_m in CLUSTER_ARRIVE_RELAXED_RE.finditer(body_cf):
                if rel_m.start() <= store_m.start():
                    continue
                ln = masked.count("\n", 0, fn.body_start + rel_m.start()) + 1
                if is_allowed(raw_lines, ln - 1):
                    continue
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "cluster-relaxed-after-dsmem",
                        f"barrier.cluster.arrive.relaxed after st.shared::cluster in {fn.name}(); "
                        "use barrier.cluster.arrive.release.aligned",
                    )
                )

        for atom_m in SPLITK_RELAXED_DONE_RE.finditer(body_mk):
            ln = masked.count("\n", 0, fn.body_start + atom_m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            findings.append(
                Finding(
                    rel,
                    ln,
                    "splitk-relaxed-done",
                    f"relaxed atomicAdd on completion counter in {fn.name}(); "
                    "use atom_add_acq_rel_gpu / splitk_arrive_last_u32 + __ldcg",
                )
            )

        if fn.kind != "__global__":
            continue

        rel_positions = [m.start() for m in SYS_RELEASE_RE.finditer(body_cf)]
        if sys_rel_call_re is not None:
            rel_positions.extend(m.start() for m in sys_rel_call_re.finditer(body_mk))
        is_sys_acq = bool(SYS_ACQUIRE_RE.search(body_cf)) or (
            sys_acq_call_re is not None and bool(sys_acq_call_re.search(body_mk))
        )

        if is_sys_acq:
            for weak_m in SYS_WEAK_LOAD_RE.finditer(body_cf):
                ln = masked.count("\n", 0, fn.body_start + weak_m.start()) + 1
                if is_allowed(raw_lines, ln - 1):
                    continue
                tok = weak_m.group(1) or weak_m.group(0)
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "sys-acquire-weak-load",
                        f"{tok} in .sys-synchronized {fn.name}(); "
                        "use ld.relaxed.sys.global.* / ld.acquire.sys.global.* for GPU<-CPU mapped-host reads",
                    )
                )

        if rel_positions:
            last_rel_pos = max(rel_positions)
            sys_bases: set[str] = set()
            for helper_re in (sys_rel_call_re, sys_acq_call_re):
                if helper_re is None:
                    continue
                for cm in helper_re.finditer(body_mk):
                    call_args, _ = _split_call_args(body_mk, cm.end() - 1)
                    for arg in call_args:
                        for am in SYS_ADDR_MEMBER_RE.finditer(arg):
                            sys_bases.add(re.sub(r"\s+", "", am.group(1)))
            host_aliases: set[str] = set()
            for decl_m in PTR_ALIAS_DECL_RE.finditer(body_mk, 0, last_rel_pos):
                alias = decl_m.group(1)
                rhs = decl_m.group(2)
                rhs_idents = re.findall(r"[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*", rhs)
                if any(_expr_is_host_mapped(id_expr, sys_bases, host_aliases) for id_expr in rhs_idents):
                    host_aliases.add(alias)
            for st_m in PLAIN_PTR_STORE_RE.finditer(body_mk, 0, last_rel_pos):
                if st_m.group("deref"):
                    stmt_start = max(
                        body_mk.rfind(";", 0, st_m.start()),
                        body_mk.rfind("{", 0, st_m.start()),
                        body_mk.rfind("}", 0, st_m.start()),
                    ) + 1
                    prefix = body_mk[stmt_start : st_m.start()].strip()
                    if prefix and not prefix.endswith(")") and prefix != "else":
                        continue
                base = st_m.group("arrow") or st_m.group("subexpr") or st_m.group("deref") or ""
                if not base or not _expr_is_host_mapped(base, sys_bases, host_aliases):
                    continue
                ln = masked.count("\n", 0, fn.body_start + st_m.start()) + 1
                if is_allowed(raw_lines, ln - 1):
                    continue
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "sys-release-plain-store",
                        f"plain store to mapped-host '{base}' before .sys release in {fn.name}(); "
                        "use st.relaxed.sys.global.* before __threadfence_system()/st.release.sys",
                    )
                )
        seen_tok_vars: set[str] = set()
        for tok_m in TOK_ID_LOAD_RE.finditer(body_mk):
            tok_var = tok_m.group(1)
            if tok_var in seen_tok_vars:
                continue
            seen_tok_vars.add(tok_var)
            gather_re = re.compile(
                rf"(?:\b(?:table|embed|emb)\w*\s*\+[^;\n]*\b{re.escape(tok_var)}\b"
                rf"|\b(?:load_row_scale|load_block)\s*\([^;\n]*\b{re.escape(tok_var)}\b)"
            )
            gather_m = gather_re.search(body_mk, tok_m.end())
            if not gather_m:
                continue
            bounds_re = re.compile(
                rf"(?:static_cast\s*<[^>]+>\s*\(\s*{re.escape(tok_var)}\s*\)|\b{re.escape(tok_var)}\b)"
                rf"\s*(?:<|>=|<=|>)"
            )
            if bounds_re.search(body_mk[tok_m.end() : gather_m.start()]):
                continue
            ln = masked.count("\n", 0, fn.body_start + gather_m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            findings.append(
                Finding(
                    rel,
                    ln,
                    "unguarded-tok-gather",
                    f"unguarded token ID '{tok_var}' gather into table/embed in {fn.name}(); "
                    "bounds-check static_cast<uint64_t>(tok) < static_cast<uint64_t>(vocab_rows)",
                )
            )
    return findings


def _split_call_args(s: str, open_paren_pos: int) -> tuple[list[str], int]:
    """Return (args, end_pos_after_close_paren) for a call starting at '('."""
    n = len(s)
    i = open_paren_pos + 1
    paren = 1
    brace = bracket = angle = 0
    start = i
    args: list[str] = []
    while i < n and paren > 0:
        ch = s[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
            if paren == 0:
                args.append(s[start:i].strip())
                return args, i + 1
        elif ch == "{":
            brace += 1
        elif ch == "}" and brace > 0:
            brace -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        elif ch == "<" and paren == 1 and brace == 0 and bracket == 0:
            angle += 1
        elif ch == ">" and angle > 0 and paren == 1 and brace == 0 and bracket == 0:
            angle -= 1
        elif ch == "," and paren == 1 and brace == 0 and bracket == 0 and angle == 0:
            args.append(s[start:i].strip())
            start = i + 1
        i += 1
    return args, i


class HostFunc(NamedTuple):
    qual_name: str
    short_name: str
    params: str
    body_start: int
    body_end: int
    start_line: int
    end_line: int


def index_host_functions(masked: str) -> list[HostFunc]:
    """Parse top-level / namespace-level C++ function bodies for hot-path audits."""
    funcs: list[HostFunc] = []
    n = len(masked)
    i = 0
    depth = 0
    while i < n:
        ch = masked[i]
        if ch == "{":
            if depth <= 3:
                prefix = masked[max(0, i - 640) : i]
                cut = max(prefix.rfind(";"), prefix.rfind("}"), prefix.rfind("{"))
                cand = prefix[cut + 1 :].strip()
                if (
                    cand
                    and not cand.startswith(("namespace", "struct", "class", "enum", "union", "if", "else", "for", "while", "switch", "try", "catch", "extern"))
                    and ")" in cand
                    and "(" in cand
                ):
                    sig = re.sub(r"\)\s*(?:noexcept\s*)?:\s*.*$", ")", cand, flags=re.S)
                    close_p = sig.rfind(")")
                    pdepth = 1
                    k = close_p - 1
                    while k >= 0 and pdepth > 0:
                        if sig[k] == ")":
                            pdepth += 1
                        elif sig[k] == "(":
                            pdepth -= 1
                        k -= 1
                    if pdepth == 0:
                        open_p = k + 1
                        nm = re.search(r"([A-Za-z_~]\w*(?:::[A-Za-z_~]\w*)*)\s*$", sig[:open_p].rstrip())
                        if nm:
                            qual = nm.group(1)
                            short = qual.rsplit("::", 1)[-1]
                            if short not in ("if", "for", "while", "switch", "catch", "operator", "alignas", "decltype"):
                                body_end = _skip_balanced(masked, i, "{", "}")
                                start_ln = masked.count("\n", 0, i) + 1
                                end_ln = masked.count("\n", 0, body_end) + 1
                                funcs.append(
                                    HostFunc(qual, short, sig[open_p + 1 : close_p], i, body_end, start_ln, end_ln)
                                )
                                i = body_end
                                continue
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
        i += 1
    return funcs


def _is_setup_function(fn: HostFunc | None) -> bool:
    if fn is None:
        return False
    short = fn.short_name
    if short.startswith("~"):
        return True
    if "::" in fn.qual_name:
        cls = fn.qual_name.rsplit("::", 2)[-2]
        if cls == short:
            return True
    return bool(SETUP_FN_PREFIX_RE.match(short))


def _enclosing_host_func(funcs: list[HostFunc], pos: int) -> HostFunc | None:
    for fn in funcs:
        if fn.body_start <= pos < fn.body_end:
            return fn
    return None


def find_model_fastpath_hazards(
    rel: str,
    comment_free: str,
    masked: str,
    raw_lines: list[str],
) -> list[Finding]:
    """Check model-family fast-path contracts: UVA embed, stack H2D, hot DeviceBuffer, silent graph disables."""
    norm_rel = rel.replace("\\", "/")
    path_rel = PurePosixPath(norm_rel)
    parts = path_rel.parts
    if len(parts) < 4 or parts[0:2] != ("src", "models"):
        return []
    fname = path_rel.name
    family_cpp = parts[2] != "common" and path_rel.suffix == ".cpp"
    shared_stage = norm_rel == "src/models/common/stage.h"
    if not family_cpp and not shared_stage:
        return []

    findings: list[Finding] = []
    host_funcs = index_host_functions(masked)

    # Check each embedding owner independently. A PLE or expert pin is unrelated.
    if shared_stage or fname.startswith("load"):
        for fn in host_funcs:
            body = masked[fn.body_start : fn.body_end]
            if not re.search(r"\b(?:embed_on_host|embed_pinned)\b", body):
                continue
            if re.search(r"\bupload_host_embedding\s*\(", body) and not re.search(
                r"\bembed_pinned\b|\bembed_on_host\b(?!\s*=\s*false\b)", body
            ):
                continue
            pin = re.search(r"\btry_pin\s*\(", body)
            if pin is None or re.search(r"\btry_map\s*\(", body[: pin.start()]):
                continue
            ln = fn.start_line + body.count("\n", 0, pin.start())
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "host-embed-skip-trymap",
                        "host embedding load uses try_pin() without attempting UVA cuda::try_map() first; "
                        "try_map() avoids embed_on_host=true and preserves device drafts / mega-graphs",
                    )
                )
    if shared_stage:
        return findings

    cf_lines = comment_free.split("\n")

    is_model_hot = (len(parts) == 4 and fname in MODEL_HOT_BASENAMES) or (
        len(parts) == 5 and parts[3] in MODEL_SUBDIR_HOT_DIRS and parts[4] in MODEL_SUBDIR_HOT_BASENAMES
    )
    if is_model_hot:
        for m in MEMCPY_ASYNC_RE.finditer(masked):
            args, _ = _split_call_args(masked, m.end() - 1)
            if len(args) < 4 or "cudaMemcpyHostToDevice" not in args[3]:
                continue
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            fn = _enclosing_host_func(host_funcs, m.start())
            if _is_setup_function(fn):
                continue
            fn_lo = (fn.start_line - 1) if fn else 0
            fn_hi = min(len(cf_lines), fn.end_line if fn else len(cf_lines))
            note_lo = max(fn_lo, ln - 1 - 10)
            note_hi = min(fn_hi, ln - 1 + 3)
            if any("pageable_h2d" in cf_lines[j] for j in range(note_lo, note_hi)):
                continue

            src = args[1].strip()
            body_prefix = masked[fn.body_start : m.start()] if fn else masked[: m.start()]
            params_str = fn.params if fn else ""

            dm = re.match(r"^([A-Za-z_]\w*)\s*\.\s*data\s*\(\s*\)", src)
            if dm:
                var = dm.group(1)
                if var in {cm.group(1) for cm in STACK_CONTAINER_DECL_RE.finditer(body_prefix)}:
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "hot-stack-h2d",
                            f"cudaMemcpyAsync H2D reads stack container '{var}.data()' in {fn.short_name if fn else fname}(); "
                            "stage through persistent cuda::PinnedHost/MappedHost buffer",
                        )
                    )
                    continue

            am = re.match(r"^&\s*([A-Za-z_]\w*)((?:\.[A-Za-z_]\w*|\[[^\]]*\])*)$", src)
            if am:
                var = am.group(1)
                if PINNED_REF_HINT_RE.search(src) or var in ("state_", "scratch_", "weights_"):
                    continue
                is_pinned_ref = False
                is_local_or_host_ref = False
                for dm2 in STACK_SCALAR_OR_REF_DECL_RE.finditer(body_prefix):
                    if dm2.group(2) != var:
                        continue
                    ptr_or_ref = (dm2.group(1) or "").strip()
                    init_expr = (dm2.group(3) or "").strip()
                    if ptr_or_ref == "*" or (ptr_or_ref == "&" and PINNED_REF_HINT_RE.search(init_expr)):
                        is_pinned_ref = True
                    else:
                        is_local_or_host_ref = True
                if not is_local_or_host_ref and not is_pinned_ref:
                    pm = re.search(rf"(?:^|,)\s*([^,]*?)\b{re.escape(var)}\b\s*(?:=|,|$)", params_str)
                    if pm:
                        ptype = pm.group(1)
                        if "*" not in ptype and (
                            "&" not in ptype or ("const" in ptype and not PINNED_REF_HINT_RE.search(ptype))
                        ):
                            is_local_or_host_ref = True
                if is_local_or_host_ref and not is_pinned_ref:
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "hot-stack-h2d",
                            f"cudaMemcpyAsync H2D takes address of stack/pageable '{src}' in {fn.short_name if fn else fname}(); "
                            "stage through persistent cuda::PinnedHost/MappedHost buffer",
                        )
                    )

        for m in DEVICE_BUF_ALLOC_RE.finditer(masked):
            open_pos = m.end() - 1
            open_ch = m.group(2)
            close_pos = _skip_balanced(masked, open_pos, open_ch, ")" if open_ch == "(" else "}")
            if not masked[open_pos + 1 : max(open_pos + 1, close_pos - 1)].strip():
                continue
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            fn = _enclosing_host_func(host_funcs, m.start())
            if fn is None or _is_setup_function(fn):
                continue
            findings.append(
                Finding(
                    rel,
                    ln,
                    "hot-device-buffer-alloc",
                    f"cuda::DeviceBuffer allocation inside hot {fn.short_name}() triggers synchronous cudaMalloc/cudaFree; "
                    "allocate from nn::Ctx or persistent state arena",
                )
            )

    def has_fn_telemetry(idx_line: int, fn: HostFunc | None) -> bool:
        lo = max((fn.start_line - 1) if fn else 0, idx_line - 10)
        hi = min(len(cf_lines), fn.end_line if fn else len(cf_lines), idx_line + 8)
        return any(any(tok in cf_lines[j] for tok in GRAPH_TELEMETRY_TOKENS) for j in range(lo, hi))

    for pat, kind, skip_eager in (
        (SILENT_GRAPHS_OFF_RE, "graphs_enabled_ = false", True),
        (SILENT_MEGA_OFF_RE, "solo_drafter_mega/use_mega = false", False),
        (SILENT_DEVICE_DRAFTS_OFF_RE, "hardcoded supports_device_drafts = false", False),
    ):
        for m in pat.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            fn = _enclosing_host_func(host_funcs, m.start())
            if skip_eager and fn is not None and EAGER_FN_NAME_RE.search(fn.qual_name):
                continue
            if not has_fn_telemetry(ln - 1, fn):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "silent-graph-disable",
                        f"silent fast-path disable ({kind}) without perf::state() reason telemetry",
                    )
                )

    if norm_rel.startswith("src/models/"):
        for m in GRAPH_FALLBACK_CHECK_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            line_text = cf_lines[ln - 1] if ln - 1 < len(cf_lines) else ""
            if re.search(r"\breturn\b", line_text):
                continue
            fn = _enclosing_host_func(host_funcs, m.start())
            lo = max((fn.start_line - 1) if fn else 0, ln - 4)
            hi = min(len(cf_lines), fn.end_line if fn else len(cf_lines), ln + 12)
            window = "\n".join(cf_lines[lo:hi])
            has_note = bool(re.search(r"\b(?:perf::state\(\)|ps)\s*\.\s*note\s*\(", window))
            if not has_note:
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "silent-graph-fallback",
                        "GraphReplay::fallback branch without perf::state().note(...) telemetry",
                    )
                )

    return findings


def find_family_tree_hazards(
    masked_by_file: dict[str, str],
    raw_lines_by_file: dict[str, list[str]],
) -> list[Finding]:
    """Cross-file per-family structural checks: dead L2PersistPartition members & missing copy_kv_pages."""
    families: dict[str, list[str]] = {}
    for rel in masked_by_file:
        parts = PurePosixPath(rel.replace("\\", "/")).parts
        if len(parts) >= 4 and parts[0:2] == ("src", "models") and parts[2] != "common":
            families.setdefault(parts[2], []).append(rel)

    findings: list[Finding] = []
    for fam, rels in sorted(families.items()):
        fam_masked = "\n".join(masked_by_file[r] for r in rels)
        headers = [r for r in sorted(rels) if r.endswith(".h")]
        checks = (
            (
                bool(L2_PERSIST_CTOR_RE.search(fam_masked)) or bool(L2_APPLY_WINDOW_RE.search(fam_masked)),
                L2_PERSIST_MEMBER_RE,
                "dead-l2-persist-member",
                lambda m: (
                    f"L2PersistPartition member '{m.group(1)}' in family '{fam}' is never constructed or applied via apply_l2_access_window()"
                ),
            ),
            (
                bool(COPY_KV_PAGES_OVERRIDE_RE.search(fam_masked)),
                SET_SLOT_PAGES_OVERRIDE_RE,
                "paged-runtime-missing-copy-kv-pages",
                lambda _m: (
                    f"paged Model in family '{fam}' overrides set_slot_pages() without overriding copy_kv_pages(); "
                    "base no-op breaks reuse=checkpoint/parked tail-page copies"
                ),
            ),
        )
        for satisfied, pattern, rule, msg_fn in checks:
            if satisfied:
                continue
            for r in headers:
                mk = masked_by_file[r]
                raw = raw_lines_by_file[r]
                for m in pattern.finditer(mk):
                    ln = mk.count("\n", 0, m.start()) + 1
                    if not is_allowed(raw, ln - 1):
                        findings.append(Finding(r, ln, rule, msg_fn(m)))

        if REGISTER_FACTORY_RE.search(fam_masked):
            has_init_all = bool(INIT_PERF_GATES_CALL_RE.search(fam_masked))
            has_explicit = (
                bool(L2_HINTS_HIT_RE.search(fam_masked))
                and bool(PREFILL_GEMM_PIN_HIT_RE.search(fam_masked))
                and bool(MOE_MMA_HIT_RE.search(fam_masked))
            )
            if not (has_init_all or has_explicit):
                target_rel = next(
                    (r for r in sorted(rels) if REGISTER_FACTORY_RE.search(masked_by_file[r])),
                    sorted(rels)[0],
                )
                findings.append(
                    Finding(
                        target_rel,
                        1,
                        "missing-family-perf-gates",
                        f"model family '{fam}' must initialize l2_hints, prefill_gemm_pin, and moe_mma "
                        "(call init_perf_gates() in runtime constructor)",
                    )
                )
    return findings


def _is_range_allowed(raw_lines: list[str], start_ln: int, end_ln: int) -> bool:
    return any(is_allowed(raw_lines, ln - 1) for ln in range(start_ln, end_ln + 1))


def _neg_cap_guards_fast_path(expr: str) -> bool:
    if "&&" not in expr:
        return False
    neg_matches = list(NEG_CAP_TERM_RE.finditer(expr))
    if not neg_matches:
        return False
    chars = list(expr)
    for m in neg_matches:
        end = m.end()
        if end > 0 and expr[end - 1] == "(":
            end = _skip_balanced(expr, end - 1, "(", ")")
        for k in range(m.start(), min(end, len(chars))):
            chars[k] = " "
    return bool(FAST_PATH_PRED_RE.search("".join(chars)))


def find_dispatch_monotonicity_hazards(
    rel: str,
    masked: str,
    raw_lines: list[str],
    device_ranges: list[tuple[int, int]] | None = None,
) -> list[Finding]:
    """Block GPU capability-inversion patterns: negated-capability dispatch, raw SM dispatch, and ternary BF16 short-circuits."""
    norm_rel = rel.replace("\\", "/")
    findings: list[Finding] = []
    dev_spans = device_ranges or []

    def in_device_body(line_no: int) -> bool:
        return any(lo <= line_no <= hi for lo, hi in dev_spans)

    in_dispatch_tree = norm_rel.startswith(("src/nn/", "src/kernels/", "src/models/"))
    fname = PurePosixPath(norm_rel).name

    if in_dispatch_tree and not fname.startswith("load") and fname != "probe.cpp":
        for m in IF_KW_RE.finditer(masked):
            open_p = m.end() - 1
            close_p = _skip_balanced(masked, open_p, "(", ")")
            cond = masked[open_p + 1 : max(open_p + 1, close_p - 1)]
            if not _neg_cap_guards_fast_path(cond):
                continue
            if EARLY_REJECT_BODY_RE.match(masked[close_p:]):
                continue
            start_ln = masked.count("\n", 0, m.start()) + 1
            end_ln = masked.count("\n", 0, close_p) + 1
            if _is_range_allowed(raw_lines, start_ln, end_ln):
                continue
            findings.append(
                Finding(
                    rel,
                    start_ln,
                    "neg-capability-dispatch",
                    "negated GPU capability guard gates a fast-path dispatch (causes capability inversion); "
                    "order higher-capability fast paths first and fall through instead",
                )
            )
        for m in BOOL_DECL_STMT_RE.finditer(masked):
            expr = m.group(1)
            if not _neg_cap_guards_fast_path(expr):
                continue
            start_ln = masked.count("\n", 0, m.start()) + 1
            end_ln = masked.count("\n", 0, m.end()) + 1
            if _is_range_allowed(raw_lines, start_ln, end_ln):
                continue
            findings.append(
                Finding(
                    rel,
                    start_ln,
                    "neg-capability-dispatch",
                    "negated GPU capability guard gates a fast-path boolean (causes capability inversion); "
                    "order higher-capability fast paths first and fall through instead",
                )
            )

    if in_dispatch_tree and norm_rel not in RAW_SM_DISPATCH_ALLOWED_FILES:
        mk_lines = masked.split("\n")
        pp_stack: list[bool] = []
        for idx, code in enumerate(mk_lines):
            if pm := PP_IF_RE.match(code):
                kw, rest = pm.group(1), pm.group(2)
                if kw == "endif":
                    if pp_stack:
                        pp_stack.pop()
                elif kw == "else":
                    if pp_stack:
                        pp_stack[-1] = False
                elif kw == "elif":
                    is_dev_pp = "__CUDA_ARCH__" in rest and "!defined(__CUDA_ARCH__)" not in rest.replace(" ", "")
                    if pp_stack:
                        pp_stack[-1] = is_dev_pp
                elif kw == "ifndef":
                    pp_stack.append(False)
                else:
                    is_dev_pp = "__CUDA_ARCH__" in rest and "!defined(__CUDA_ARCH__)" not in rest.replace(" ", "")
                    pp_stack.append(is_dev_pp)
                continue
            if not code.strip() or any(pp_stack):
                continue
            ln = idx + 1
            if in_device_body(ln) or is_allowed(raw_lines, idx):
                continue
            if sm_m := RAW_SM_DISPATCH_RE.search(code):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "raw-sm-dispatch",
                        f"raw SM dispatch '{sm_m.group(0).strip()}' in host code; "
                        "use typed gpu::Facts capability flags or gpu::has_sm120a_image()",
                    )
                )

    if norm_rel.startswith("src/nn/"):
        for m in TERNARY_BF16_SHORTCIRCUIT_RE.finditer(masked):
            start_ln = masked.count("\n", 0, m.start()) + 1
            end_ln = masked.count("\n", 0, m.end()) + 1
            if _is_range_allowed(raw_lines, start_ln, end_ln):
                continue
            findings.append(
                Finding(
                    rel,
                    start_ln,
                    "ternary-bf16-shortcircuit",
                    "ternary return short-circuits directly to bf16/bf16_dequant, skipping intermediate fast paths; "
                    "fold threshold into the if-condition and fall through",
                )
            )

    return findings


def find_unchecked_cuda_calls(rel: str, masked: str, raw_lines: list[str]) -> list[Finding]:
    """Detect unchecked critical CUDA/cuBLASLt calls and literal null-stream cudaLaunchHostFunc()."""
    findings: list[Finding] = []
    for m in UNCHECKED_CUDA_CALL_RE.finditer(masked):
        fn = m.group(1)
        open_pos = m.end() - 1
        ln = masked.count("\n", 0, m.start()) + 1
        if is_allowed(raw_lines, ln - 1):
            continue
        if fn == "cudaLaunchHostFunc":
            arg0 = _first_call_arg(masked, open_pos)
            if NULL_STREAM_ARG_RE.fullmatch(arg0):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "default-stream-host-func",
                        "cudaLaunchHostFunc() on literal null/default stream serializes all legacy streams; pass an explicit stream",
                    )
                )
        if not _is_cuda_call_checked(masked, m.start(), open_pos):
            findings.append(
                Finding(
                    rel,
                    ln,
                    "unchecked-cuda-error",
                    f"unchecked {fn}() return value; wrap in CUDA_CHECK()/kernels::blas::check() or inspect cudaError_t",
                )
            )
    return findings


def layer_of(rel: str) -> str | None:
    if rel.startswith("src/core/"):
        return "core"
    if rel.startswith("src/mem/"):
        return "mem"
    if rel.startswith("src/cuda/"):
        return "cuda"
    if rel.startswith("src/kernels/"):
        return "kernels"
    if rel.startswith("src/lora/"):
        return "lora"
    if rel.startswith("src/nn/"):
        return "nn"
    if rel.startswith("src/weights/"):
        return "weights"
    if rel.startswith("src/text/"):
        return "text"
    if rel.startswith(COMMON_MODELS_DIR) and rel != REGISTRY_FILE:
        return "common"
    return None


def is_model_leak_checked_file(rel: str) -> bool:
    return (
        rel.startswith(KERNEL_NN_DIRS)
        or rel.startswith(TEXT_DIRS)
        or rel.startswith(LORA_DIRS)
        or rel.startswith(WEIGHTS_DIRS)
        or rel.startswith(SHARED_MODEL_LEAK_DIRS)
        or (rel.startswith(COMMON_MODELS_DIR) and rel not in {REGISTRY_FILE, MODEL_H_FILE})
    )


def _is_static_gpu_buffer_fn_decl(code: str, ident_end: int) -> bool:
    tail = code[ident_end:]
    if FN_SIG_TAIL_RE.match(tail):
        return True
    if tail.lstrip().startswith("("):
        m_par = re.match(r"^\s*\(([^()]*)\)\s*;", tail)
        if m_par:
            inner = m_par.group(1).strip()
            if inner == "":
                return True
            if re.search(
                r"\b(?:const\s+)?(?:void|bool|int|unsigned|float|double|std::\w+|Stream|int\d+_t|uint\d+_t)\s+[*&]?\s*[A-Za-z_]\w*",
                inner,
            ):
                return True
    return False


def find_static_gpu_buffers(rel: str, masked: str, raw_lines: list[str]) -> list[Finding]:
    """Detect static, thread_local, or namespace-scope owning CUDA RAII buffers in HOT_DIRS."""
    if not rel.startswith(HOT_DIRS):
        return []
    mk_lines = masked.split("\n")
    # Also detect file-local struct/class wrappers containing CUDA RAII fields.
    local_raii_types: set[str] = set()
    for m_def in re.finditer(r"\b(?:struct|class)\s+([A-Za-z_]\w*)\s*(?:final\s*)?\{", masked):
        close = _matching_brace_end(masked, m_def.end() - 1)
        if close > m_def.end() and re.search(CUDA_RAII_TYPE_RE, masked[m_def.end() : close]):
            local_raii_types.add(m_def.group(1))
    local_static_re = (
        re.compile(
            r"\b(?:static|thread_local)\s+(?:inline\s+)?(?:const\s+)?"
            r"(?:std::(?:array|vector|unique_ptr|optional)\s*<[^;{}]*"
            r"\b(?:" + "|".join(re.escape(t) for t in sorted(local_raii_types)) + r")\b[^;{}]*>"
            r"|\b(?:" + "|".join(re.escape(t) for t in sorted(local_raii_types)) + r")\b)"
            r"\s+([A-Za-z_]\w*)\b"
        )
        if local_raii_types
        else None
    )
    hits: list[Finding] = []
    # Track scope kinds per open brace: 'ns' for namespace blocks, 'other' for class/struct/fn/block.
    scope_stack: list[str] = []
    pending_ns = False
    for idx, raw in enumerate(raw_lines):
        code = mk_lines[idx] if idx < len(mk_lines) else ""
        if code.strip() and not is_allowed(raw_lines, idx):
            ln = idx + 1
            in_ns_only = all(k == "ns" for k in scope_stack)
            m = STATIC_GPU_BUFFER_RE.search(code)
            if m and not _is_static_gpu_buffer_fn_decl(code, m.end(1)):
                hits.append(
                    Finding(
                        rel,
                        ln,
                        "static-gpu-buffer",
                        f"static/thread_local owning CUDA RAII buffer '{m.group(1)}' in hot-path file; "
                        "pass caller-owned nn::Ctx/Arena scratch instead",
                    )
                )
            elif (
                local_static_re
                and (m_loc := local_static_re.search(code))
                and not code[m_loc.end(1) :].lstrip().startswith("(")
                and not _is_static_gpu_buffer_fn_decl(code, m_loc.end(1))
            ):
                hits.append(
                    Finding(
                        rel,
                        ln,
                        "static-gpu-buffer",
                        f"static/thread_local wrapper '{m_loc.group(1)}' holding CUDA RAII buffer in hot-path file; "
                        "pass caller-owned scratch instead",
                    )
                )
            elif in_ns_only and (m_ns := NAMESPACE_GPU_BUFFER_RE.search(code)):
                if not _is_static_gpu_buffer_fn_decl(code, m_ns.end(1)):
                    hits.append(
                        Finding(
                            rel,
                            ln,
                            "static-gpu-buffer",
                            f"file/namespace-scope owning CUDA RAII buffer '{m_ns.group(1)}' in hot-path file; "
                            "pass caller-owned nn::Ctx/Arena scratch instead",
                        )
                    )
        # Advance brace stack for this line.
        pos = 0
        line_len = len(code)
        if re.search(r"\bnamespace\b", code):
            pending_ns = True
        while pos < line_len:
            ch = code[pos]
            if ch == "{":
                if pending_ns:
                    scope_stack.append("ns")
                    pending_ns = False
                else:
                    scope_stack.append("other")
            elif ch == "}":
                if scope_stack:
                    scope_stack.pop()
                pending_ns = False
            elif ch == ";":
                pending_ns = False
            pos += 1
    cap = STATIC_GPU_BUFFER_LEGACY_ALLOWLIST.get(rel, 0)
    if len(hits) > cap:
        return hits[cap:]
    return []


def _count_static_gpu_buffer_hits(rel: str, masked: str, raw_lines: list[str]) -> int:
    if not rel.startswith(HOT_DIRS):
        return 0
    saved = STATIC_GPU_BUFFER_LEGACY_ALLOWLIST.get(rel, 0)
    if saved:
        STATIC_GPU_BUFFER_LEGACY_ALLOWLIST[rel] = 0
    try:
        return len(find_static_gpu_buffers(rel, masked, raw_lines))
    finally:
        if saved:
            STATIC_GPU_BUFFER_LEGACY_ALLOWLIST[rel] = saved


def _load_host_target_files(root: Path) -> frozenset[str]:
    cmake = root / "CMakeLists.txt"
    if not cmake.is_file():
        return frozenset()
    txt = re.sub(r"#[^\n]*", "", cmake.read_text(encoding="utf-8", errors="replace"))
    out: set[str] = set()
    for m in re.finditer(
        r"\b(?:seppia_static_library|add_library)\s*\(\s*(seppia_models_(?:plan|probe|tables)|[A-Za-z0-9_]+_host)\b([^)]*)\)",
        txt,
        re.S,
    ):
        for tok in re.findall(r"[A-Za-z0-9_./-]+\.(?:cpp|cc|c|h|hpp)", m.group(2)):
            out.add(tok.replace("\\", "/"))
    return frozenset(out)


def _is_models_host_file(rel: str, host_target_files: frozenset[str]) -> bool:
    if rel in host_target_files:
        return True
    stem = PurePosixPath(rel).stem
    return stem.endswith("_host") or stem in MODELS_HOST_STEMS


def _extract_base_names(base_clause: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(base_clause):
        if ch in "<(":
            depth += 1
        elif ch in ">)" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(base_clause[start:idx])
            start = idx + 1
    parts.append(base_clause[start:])
    names: list[str] = []
    for raw in parts:
        cleaned = re.sub(r"\b(?:public|private|protected|virtual)\b", " ", raw).strip()
        cleaned = cleaned.split("<", 1)[0].strip()
        if cleaned:
            names.append(cleaned.rsplit("::", 1)[-1].strip())
    return names


def find_memory_contract_hazards(
    rel: str,
    comment_free: str,
    masked: str,
    raw_lines: list[str],
) -> list[Finding]:
    """Enforce S3, S4, S6, S8, S10, S12 per-file memory/admission contracts."""
    if not rel.startswith("src/"):
        return []
    findings: list[Finding] = []
    mk_lines = masked.split("\n")
    host_funcs = index_host_functions(masked)

    # S3: arena-double-peak-assign (= cuda::Arena(non_empty) and unreset storage_ = DeviceBuffer(...))
    for m in ARENA_ASSIGN_RE.finditer(masked):
        open_pos = m.end() - 1
        open_ch = m.group(1)
        close_pos = _skip_balanced(masked, open_pos, open_ch, ")" if open_ch == "(" else "}")
        inner = masked[open_pos + 1 : max(open_pos + 1, close_pos - 1)].strip()
        if not inner:
            continue
        stmt_start = max(
            masked.rfind(";", 0, m.start()),
            masked.rfind("{", 0, m.start()),
            masked.rfind("}", 0, m.start()),
        ) + 1
        prefix = masked[stmt_start : m.start()]
        if re.search(r"\b(?:auto|Arena|return|using)\b", prefix):
            continue
        ln = masked.count("\n", 0, m.start()) + 1
        if not is_allowed(raw_lines, ln - 1):
            findings.append(
                Finding(
                    rel,
                    ln,
                    "arena-double-peak-assign",
                    "reassigning Arena via `= cuda::Arena(non_empty)` causes 2x VRAM double-peak; "
                    "use `arena.resize(bytes, stream)` instead",
                )
            )

    for m in STORAGE_DEVBUF_ASSIGN_RE.finditer(masked):
        open_pos = m.end() - 1
        open_ch = m.group(1)
        close_pos = _skip_balanced(masked, open_pos, open_ch, ")" if open_ch == "(" else "}")
        inner = masked[open_pos + 1 : max(open_pos + 1, close_pos - 1)].strip()
        if not inner:
            continue
        ln = masked.count("\n", 0, m.start()) + 1
        if is_allowed(raw_lines, ln - 1):
            continue
        fn = _enclosing_host_func(host_funcs, m.start())
        lo = max((fn.start_line - 1) if fn else 0, ln - 1 - 8)
        prior = "\n".join(mk_lines[lo : ln - 1])
        if not re.search(r"\bstorage_\s*\.\s*reset\s*\(\s*\)|!\s*storage_\b", prior):
            findings.append(
                Finding(
                    rel,
                    ln,
                    "arena-double-peak-assign",
                    "`storage_ = DeviceBuffer(...)` without prior `storage_.reset()` causes 2x VRAM double-peak",
                )
            )

    # S4: discarded-raii-guard
    for m in VOID_DISCARD_GUARD_RE.finditer(masked):
        ln = masked.count("\n", 0, m.start()) + 1
        if not is_allowed(raw_lines, ln - 1):
            findings.append(
                Finding(
                    rel,
                    ln,
                    "discarded-raii-guard",
                    "explicitly discarding RAII guard (reclaim_vram/Ledger::Budget/PrefillGuard) "
                    "immediately destroys the scope; bind to a named local",
                )
            )

    for m in BARE_DISCARD_GUARD_RE.finditer(masked):
        open_pos = m.end() - 1
        open_ch = masked[open_pos]
        close_pos = _skip_balanced(masked, open_pos, open_ch, ")" if open_ch == "(" else "}")
        tail = masked[close_pos:].lstrip()
        if not tail.startswith(";"):
            continue
        if _enclosing_host_func(host_funcs, m.start()) is None:
            continue
        ln = masked.count("\n", 0, open_pos) + 1
        if not is_allowed(raw_lines, ln - 1):
            findings.append(
                Finding(
                    rel,
                    ln,
                    "discarded-raii-guard",
                    "bare discarded RAII guard call/temporary destroys scope immediately; bind to a named local",
                )
            )

    for m in VRAM_LOAN_DEF_RE.finditer(comment_free):
        prefix = comment_free[max(0, m.start() - 32) : m.end()]
        if not re.search(r"\[\[\s*nodiscard\b", prefix):
            ln = comment_free.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "discarded-raii-guard",
                        "VramLoan must be declared `[[nodiscard]]` so callers cannot silently discard reclaimed VRAM loans",
                    )
                )

    # S6: wddm-compile-time-windows (outside src/core/os*)
    if rel != "src/core/os.h" and not rel.startswith("src/core/os/"):
        for pat, desc in (
            (IF_CONSTEXPR_WIN_RE, "`if constexpr (os::k_is_windows)`"),
            (WDDM_ASSIGN_WIN_RE, "assigning compile-time `os::k_is_windows` to WDDM/VMM-parking policy"),
            (VMM_STEP_WIN_RE, "passing `os::k_is_windows` to `choose_vmm_grow_step_bytes()`"),
        ):
            for m in pat.finditer(masked):
                ln = masked.count("\n", 0, m.start()) + 1
                if not is_allowed(raw_lines, ln - 1):
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "wddm-compile-time-windows",
                            f"{desc} breaks WSL2/TCC; use runtime `facts.is_wddm` / `is_wddm_device()` / `os::is_wddm_host()`",
                        )
                    )

    # S8: seppia-check-host-memory (src/{models,tier,engine}/)
    if rel.startswith(("src/models/", "src/tier/", "src/engine/")):
        for m in SEPPIA_CHECK_CALL_RE.finditer(comment_free):
            open_pos = m.end() - 1
            args, _ = _split_call_args(comment_free, open_pos)
            if not args:
                continue
            cond = args[0]
            msg = " ".join(args[1:])
            ln = comment_free.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            hit_reason: str | None = None
            if HOST_MEM_COND_RE.search(cond):
                hit_reason = "direct host RAM/pin query in SEPPIA_CHECK"
            elif HOST_MEM_MSG_RE.search(msg):
                hit_reason = "host RAM/pin failure message in SEPPIA_CHECK"
            else:
                fn = _enclosing_host_func(host_funcs, m.start())
                lo = max((fn.start_line - 1) if fn else 0, ln - 1 - 8)
                prior = "\n".join(mk_lines[lo : ln - 1])
                if HOST_PIN_ALLOC_CALL_RE.search(prior):
                    cond_ids = set(re.findall(r"\b([A-Za-z_]\w*)\b", cond)) - {
                        "has_value",
                        "data",
                        "nullptr",
                        "true",
                        "false",
                        "static_cast",
                        "bool",
                    }
                    for var in cond_ids:
                        if re.search(
                            rf"\b{re.escape(var)}\s*=\s*[^;{{}}]*{HOST_PIN_ALLOC_CALL_RE.pattern}",
                            prior,
                        ):
                            hit_reason = f"SEPPIA_CHECK on host pin/map result '{var}'"
                            break
            if hit_reason is not None:
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "seppia-check-host-memory",
                        f"{hit_reason}; throw admission::Exhausted or degrade to pageable host memory",
                    )
                )

    # S10: verify-inside-exhausted-catch
    exhausted_spans: list[tuple[int, int]] = []
    for pat in (CATCH_EXHAUSTED_RE, ON_EXHAUSTED_FN_RE):
        for m in pat.finditer(masked):
            brace_pos = m.end() - 1
            end_pos = _skip_balanced(masked, brace_pos, "{", "}")
            exhausted_spans.append((brace_pos, end_pos))
    for m in RETRY_ON_PRESSURE_RE.finditer(masked):
        args, close_pos = _split_call_args(masked, m.end() - 1)
        if len(args) >= 3 and args[2]:
            arg2_pos = masked.find(args[2], m.end(), close_pos)
            if arg2_pos >= 0:
                exhausted_spans.append((arg2_pos, arg2_pos + len(args[2])))
    seen_verify_lines: set[int] = set()
    for lo_pos, hi_pos in exhausted_spans:
        for vm in ZERO_ARG_VERIFY_RE.finditer(masked, lo_pos, hi_pos):
            ln = masked.count("\n", 0, vm.start()) + 1
            if ln in seen_verify_lines or is_allowed(raw_lines, ln - 1):
                continue
            prefix = masked[max(0, vm.start() - 24):vm.start()]
            if prefix.rstrip().endswith("scope") and "lock_scope(" in masked:
                continue
            seen_verify_lines.add(ln)
            findings.append(
                Finding(
                    rel,
                    ln,
                    "verify-inside-exhausted-catch",
                    "global zero-arg `.verify()` inside Exhausted recovery/on_exhausted poisons unrelated resources; "
                    "pass scoped resource span `.verify({&target, 1})` or defer verification",
                )
            )

    # S12: zero-floor-vram-query (src/models/)
    if rel.startswith("src/models/"):
        for m in AVAIL_VRAM_FLOOR_RE.finditer(masked):
            callee = m.group(1)
            args, _ = _split_call_args(masked, m.end() - 1)
            is_zero = (len(args) >= 2 and bool(LITERAL_ZERO_RE.fullmatch(args[1].strip()))) or (
                callee == "try_available_vram_above_floor" and (len(args) < 2 or not args[1].strip())
            )
            if not is_zero:
                continue
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "zero-floor-vram-query",
                        f"{callee}() called with 0 floor in src/models/; pass cfg_.vram_floor_bytes",
                    )
                )

    return findings


def find_drafter_clear_caches_hazards(
    masked_by_file: dict[str, str],
    raw_lines_by_file: dict[str, list[str]],
) -> list[Finding]:
    """S5: cross-file check requiring every concrete GPU Drafter + SuffixHybridMixin to override clear_caches()."""
    classes: list[tuple[str, int, str, list[str], str]] = []
    for rel, mk in sorted(masked_by_file.items()):
        if not rel.startswith("src/"):
            continue
        for m in CLASS_INHERIT_RE.finditer(mk):
            cls_name = m.group(1)
            bases = _extract_base_names(m.group(2))
            body_start = m.end() - 1
            body_end = _skip_balanced(mk, body_start, "{", "}")
            body = mk[body_start:body_end]
            ln = mk.count("\n", 0, m.start()) + 1
            classes.append((rel, ln, cls_name, bases, body))

    findings: list[Finding] = []
    drafter_bases: set[str] = {"Drafter"}
    changed = True
    while changed:
        changed = False
        for _, _, cls_name, bases, body in classes:
            if cls_name in drafter_bases or cls_name == "SuffixHybridMixin":
                continue
            if any(b in drafter_bases for b in bases) and PURE_VIRTUAL_RE.search(body):
                drafter_bases.add(cls_name)
                changed = True

    for rel, ln, cls_name, bases, body in classes:
        raw = raw_lines_by_file[rel]
        if is_allowed(raw, ln - 1):
            continue
        if cls_name == "SuffixHybridMixin":
            if not CLEAR_CACHES_OVERRIDE_RE.search(body):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "drafter-missing-clear-caches",
                        "SuffixHybridMixin must override clear_caches() and forward to inner drafter",
                    )
                )
            continue
        if "SuffixHybridMixin" in bases:
            continue
        if not any(b in drafter_bases for b in bases):
            continue
        if PURE_VIRTUAL_RE.search(body):
            continue
        is_cpu_suffix = bool(re.search(r"\breturn\s+(?:[\w:]+::)?Kind::suffix\s*;", body)) and not bool(
            re.search(r"\b(?:GraphCache|(?:cuda::)?(?:Graph|Arena|Heap))\b", body)
        )
        if is_cpu_suffix:
            continue
        if not CLEAR_CACHES_OVERRIDE_RE.search(body):
            findings.append(
                Finding(
                    rel,
                    ln,
                    "drafter-missing-clear-caches",
                    f"concrete GPU Drafter '{cls_name}' must override clear_caches()",
                )
            )
    return findings


def find_graph_clear_hazards(
    masked_by_file: dict[str, str],
    raw_lines_by_file: dict[str, list[str]],
) -> list[Finding]:
    """S7: ban 0-arg/null GraphCache::clear() and bare cuda::Graph::reset() without trim_device_mem_pools()."""
    graph_cache_vars: set[str] = set(CANONICAL_GRAPH_CACHE_NAMES)
    vector_vars: set[str] = set()
    for rel, mk in masked_by_file.items():
        if not rel.startswith("src/models/"):
            continue
        for m in GRAPH_CACHE_DECL_RE.finditer(mk):
            end_angle = _skip_balanced(mk, m.end() - 1, "<", ">")
            nm = re.match(r"\s*([A-Za-z_]\w*)\b", mk[end_angle:])
            if nm:
                graph_cache_vars.add(nm.group(1))
        for m in STD_VECTOR_DECL_RE.finditer(mk):
            end_angle = _skip_balanced(mk, m.end() - 1, "<", ">")
            nm = re.match(r"\s*([A-Za-z_]\w*)\b", mk[end_angle:])
            if nm:
                vector_vars.add(nm.group(1))

    cache_vars = sorted(graph_cache_vars - vector_vars)
    cache_clear_re = (
        re.compile(r"\b(" + "|".join(re.escape(v) for v in cache_vars) + r")\s*\.\s*clear\s*\(")
        if cache_vars
        else None
    )
    trim_or_clear_re = re.compile(
        r"\b(?:trim_device_mem_pools|release_graphs_and_trim)\s*\("
        + (
            r"|\b(?:" + "|".join(re.escape(v) for v in cache_vars) + r")\s*\.\s*clear\s*\(\s*[^)\s]"
            if cache_vars
            else ""
        )
    )

    findings: list[Finding] = []
    for rel, mk in sorted(masked_by_file.items()):
        if not rel.startswith("src/models/"):
            continue
        raw = raw_lines_by_file[rel]
        if cache_clear_re is not None:
            for m in cache_clear_re.finditer(mk):
                args, _ = _split_call_args(mk, m.end() - 1)
                arg0 = args[0].strip() if args else ""
                if not arg0 or NULL_STREAM_ARG_RE.fullmatch(arg0):
                    ln = mk.count("\n", 0, m.start()) + 1
                    if not is_allowed(raw, ln - 1):
                        findings.append(
                            Finding(
                                rel,
                                ln,
                                "graph-clear-missing-stream",
                                f"GraphCache '{m.group(1)}.clear({arg0})' missing non-null stream; "
                                "pass explicit Stream so device graph mem pools are trimmed",
                            )
                        )

        host_funcs = index_host_functions(mk)
        catch_spans: list[tuple[int, int]] = []
        for cm in re.finditer(r"\bcatch\s*\([^)]*\)\s*\{", mk):
            bpos = cm.end() - 1
            catch_spans.append((bpos, _skip_balanced(mk, bpos, "{", "}")))

        for m in GRAPH_RESET_CALL_RE.finditer(mk):
            var = m.group(1)
            fn = _enclosing_host_func(host_funcs, m.start())
            if fn is not None and fn.short_name.startswith("~"):
                continue
            fn_body = mk[fn.body_start : fn.body_end] if fn else ""
            fn_params = fn.params if fn else ""
            is_graph = bool(
                re.search(r"graph", var, re.IGNORECASE)
                or re.search(rf"\b(?:cuda::)?Graph\s*[&*]?\s*\b{re.escape(var)}\b", fn_params + "\n" + fn_body)
                or re.search(rf"\b{re.escape(var)}\s*=\s*[^;\n]*graph", fn_body, re.IGNORECASE)
            )
            if not is_graph:
                continue
            after = mk[m.end() : m.end() + 180]
            if re.match(
                rf"\s*;\s*(?:[A-Za-z_]\w*(?:\.|->))*{re.escape(var)}\s*(?:=\s*(?:(?:seppia::)?cuda::)?Graph::capture|\.\s*capture\s*\()",
                after,
            ):
                continue
            ln = mk.count("\n", 0, m.start()) + 1
            if is_allowed(raw, ln - 1):
                continue
            enclosing_catch = next(((lo, hi) for lo, hi in catch_spans if lo <= m.start() < hi), None)
            if enclosing_catch is not None:
                if not trim_or_clear_re.search(mk[enclosing_catch[0] : enclosing_catch[1]]):
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "graph-clear-missing-stream",
                            f"bare `{var}.reset()` inside catch without `cuda::trim_device_mem_pools(stream)`",
                        )
                    )
                continue
            if fn is None:
                continue
            has_stream_ctx = fn.short_name == "clear_caches" or bool(
                re.search(
                    r"\b(?:Stream|cudaStream_t|stream_|last_stream_|main_stream_|capture_stream_)\b|\.\s*stream\s*\(",
                    fn_params + "\n" + fn_body,
                )
            )
            if has_stream_ctx and not trim_or_clear_re.search(fn_body):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "graph-clear-missing-stream",
                        f"bare `{var}.reset()` in {fn.short_name}() without `cuda::trim_device_mem_pools(stream)` "
                        "or `release_graphs_and_trim()`",
                    )
                )
    return findings


def find_fatal_cuda_error_completeness(
    masked_by_file: dict[str, str],
    raw_lines_by_file: dict[str, list[str]],
) -> list[Finding]:
    """S9: assert is_fatal_cuda_error_code() / cuda/check.h includes cudaErrorLaunchTimeout (702)."""
    findings: list[Finding] = []
    for rel in ("src/cuda/error.h", "src/cuda/check.h"):
        mk = masked_by_file.get(rel)
        if mk is None:
            continue
        raw = raw_lines_by_file[rel]
        for m in FATAL_CUDA_CODE_FN_RE.finditer(mk):
            body_start = m.end() - 1
            body_end = _skip_balanced(mk, body_start, "{", "}")
            body = mk[body_start:body_end]
            if not re.search(r"\bcase\s+702\s*:|\bcudaErrorLaunchTimeout\b", body):
                ln = mk.count("\n", 0, m.start()) + 1
                if not is_allowed(raw, ln - 1):
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "fatal-cuda-error-completeness",
                            "is_fatal_cuda_error_code() must include cudaErrorLaunchTimeout (702)",
                        )
                    )
        if rel == "src/cuda/check.h":
            for m in FATAL_CUDA_ERR_FN_RE.finditer(mk):
                body_start = m.end() - 1
                body_end = _skip_balanced(mk, body_start, "{", "}")
                body = mk[body_start:body_end]
                delegates = "is_fatal_cuda_error_code(" in body
                has_702 = bool(re.search(r"\bcudaErrorLaunchTimeout\b|\bcase\s+702\s*:", mk if delegates else body))
                if not has_702:
                    ln = mk.count("\n", 0, m.start()) + 1
                    if not is_allowed(raw, ln - 1):
                        findings.append(
                            Finding(
                                rel,
                                ln,
                                "fatal-cuda-error-completeness",
                                "src/cuda/check.h is_fatal_error() must cover cudaErrorLaunchTimeout (702)",
                            )
                        )
    return findings


def scan_file(
    path: Path,
    root: Path = ROOT,
    device_ranges: list[tuple[int, int]] | None = None,
    lines: list[str] | None = None,
    comment_free: str | None = None,
    masked: str | None = None,
    host_target_files: frozenset[str] | None = None,
    leak_regexes: tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]] | None = None,
) -> list[Finding]:
    rel = path.relative_to(root).as_posix()
    if lines is None or comment_free is None or masked is None:
        text = path.read_text(encoding="utf-8", errors="replace")
        if lines is None:
            lines = text.splitlines()
        if comment_free is None or masked is None:
            comment_free, masked = strip_comments_and_mask(text)
    if host_target_files is None:
        host_target_files = _load_host_target_files(root)
    cf_lines = comment_free.split("\n")
    mk_lines = masked.split("\n")
    out: list[Finding] = []
    is_hot = rel.startswith(HOT_DIRS)
    is_pin = rel.startswith(PIN_DIRS)
    is_getenv_forbidden = not rel.startswith(GETENV_ALLOWED_PREFIXES)
    is_kernel = rel.startswith("src/kernels/") or "/kernels/" in rel or path.suffix in {".cu", ".cuh"}
    in_models_cuda = rel.startswith("src/models/") and not _is_models_host_file(rel, host_target_files)
    in_raw_ram_banned = in_models_cuda or rel.startswith(("src/kernels/", "src/tier/")) or rel == "src/engine/live.cpp"
    in_host_mem_info_banned = in_models_cuda or rel.startswith("src/kernels/")
    is_text = rel.startswith(TEXT_DIRS)
    is_model_leak_checked = is_model_leak_checked_file(rel)
    model_leak_hits: list[Finding] = []
    layer = layer_of(rel)
    dev_spans = device_ranges or []
    parts = PurePosixPath(rel).parts
    if (
        len(parts) >= 4
        and parts[0:2] == ("src", "models")
        and parts[2] != "common"
        and path.suffix in {".cu", ".cuh"}
        and parts[3] != "kernels"
    ):
        out.append(
            Finding(
                rel,
                1,
                "family-kernel-dir",
                f"family CUDA file '{rel}' must live under src/models/{parts[2]}/kernels/",
            )
        )

    def in_device_body(line_no: int) -> bool:
        return any(lo <= line_no <= hi for lo, hi in dev_spans)

    for idx, raw in enumerate(lines):
        no_comment = cf_lines[idx] if idx < len(cf_lines) else ""
        code = mk_lines[idx] if idx < len(mk_lines) else ""
        if not code.strip():
            continue
        if is_allowed(lines, idx):
            continue

        ln = idx + 1
        if layer is not None:
            if m := LAYER_INCLUDE_LEAK_RE[layer].search(no_comment):
                out.append(
                    Finding(rel, ln, "layer-include-leak", f"forbidden upper-layer include '{m.group(0).strip()}' in {layer}")
                )
        if is_model_leak_checked:
            if hit := _find_model_leak_line_hit(rel, ln, no_comment, is_text, layer, leak_regexes):
                model_leak_hits.append(hit)
        if DEVICE_SYNC_RE.search(code):
            out.append(Finding(rel, ln, "device-sync", "cudaDeviceSynchronize() stalls all GPU streams"))
        if rel not in RAW_SET_DEVICE_ALLOWED_FILES and (m := RAW_SET_DEVICE_RE.search(code)):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-set-device",
                    f"{m.group(1)}() outside src/cuda/check.h; use cuda::DeviceGuard, "
                    "cuda::NothrowDeviceGuard, or cuda::bind_thread_device()",
                )
            )
        if rel.startswith("src/") and (m := RAW_NONOWNING_STREAM_MEMBER_RE.search(code)):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-nonowning-stream-member",
                    f"non-owning Stream cache '{m.group(1)}' risks dangling handle teardown; "
                    "use cuda::Event / cuda::ActivityFence or cuda::PinnedRing",
                )
            )
        if (
            rel.startswith("src/")
            and rel not in RAW_DOORBELL_ALLOWED_FILES
            and (m := RAW_DOORBELL_PROTOCOL_RE.search(code))
        ):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-doorbell-protocol",
                    f"direct doorbell protocol access '{m.group(0).strip()}' outside src/cuda/doorbell.h; "
                    "route through cuda::Doorbell / cuda::DoorbellScope",
                )
            )
        if rel == "src/cuda/error.h" and UNCONDITIONAL_304_EXHAUSTED_RE.search(code):
            out.append(
                Finding(
                    rel,
                    ln,
                    "driver-error-non-device-error",
                    "case 304 unconditionally returns exhausted; gate on device_healthy probe to escalate device-lost 304",
                )
            )
        if rel != "src/cuda/check.h" and rel.startswith("src/") and LOCAL_STREAM_DRAIN_DUP_RE.search(code):
            out.append(
                Finding(
                    rel,
                    ln,
                    "local-stream-drain-dup",
                    "duplicate local StreamDrain type; use cuda::StreamDrain from src/cuda/check.h",
                )
            )
        if rel.startswith(("src/tier/", "src/nn/", "src/models/")) and HAND_ROLLED_PINNED_RING_RE.search(code):
            window = "\n".join(mk_lines[max(0, idx - 3) : min(len(mk_lines), idx + 6)])
            if ("ring_ev" in window or "io_stage_ev" in window or "ring_used" in window or "in_flight" in window) and "ple_host_ring" not in code:
                out.append(
                    Finding(
                        rel,
                        ln,
                        "direct-pinned-ring-bypass",
                        "hand-rolled std::array<PinnedHost, N> + Event staging ring; use cuda::PinnedRing<T>",
                    )
                )
        if rel.startswith(UNSCOPED_LEDGER_VERIFY_DIRS) and UNSCOPED_LEDGER_VERIFY_CALL_RE.search(code):
            out.append(
                Finding(
                    rel,
                    ln,
                    "unscoped-ledger-verify",
                    "0-arg ledger.verify() on GPU path; pass explicit device resource span",
                )
            )
        if rel not in RAW_HOST_PIN_ALLOWED_FILES and (m := RAW_HOST_PIN_RE.search(code)):
            out.append(Finding(rel, ln, "raw-host-pin", f"{m.group(1)}() bypasses cuda::PinnedHost/MappedHost budget/headroom"))
        if rel not in RAW_MEMCPY_BATCH_ALLOWED_FILES and RAW_MEMCPY_BATCH_RE.search(code):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-memcpy-batch",
                    "cudaMemcpyBatchAsync() bypasses cuda::DmaBatch WDDM host-alias resolution",
                )
            )
        if rel not in RAW_MEM_GET_INFO_ALLOWED_FILES and (m := RAW_MEM_GET_INFO_RE.search(code)):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-mem-get-info",
                    f"{m.group(1)}() outside src/cuda/probe.cpp; route through cuda::probe",
                )
            )
        if (
            rel.startswith("src/")
            and rel not in RAW_VRAM_INFO_ALLOWED_FILES
            and (m := RAW_VRAM_INFO_SIZING_RE.search(code))
        ):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-vram-info-sizing",
                    f"{m.group(0).strip()}) bypasses Ledger/vram_floor; use cuda::available_vram_above_floor() or cuda::observe_memory()",
                )
            )
        if (
            rel.startswith("src/models/")
            and rel.endswith("/probe.cpp")
            and (m := PROBE_LIVE_OS_QUERY_RE.search(code))
        ):
            out.append(
                Finding(
                    rel,
                    ln,
                    "probe-live-os-query",
                    f"{m.group(0).strip()}) inside model probe.cpp; consume deterministic FootprintProbeInput",
                )
            )
        if rel == "src/core/os/mem.cpp":
            if FAIL_OPEN_RAM_HEADROOM_RE.search(code):
                out.append(
                    Finding(
                        rel,
                        ln,
                        "fail-open-ram-headroom",
                        "has_ram_headroom must fail closed (return false) when total_bytes == 0",
                    )
                )
        if (
            rel.startswith(RAW_DEVICE_VRAM_INFO_DIRS)
            and rel not in RAW_VRAM_INFO_ALLOWED_FILES
            and (m := RAW_DEVICE_VRAM_INFO_RE.search(code))
        ):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-device-vram-info",
                    f"{m.group(1)}() bypasses Ledger/vram_floor; use cuda::available_vram_above_floor()",
                )
            )
        if in_raw_ram_banned and (m := RAW_RAM_AVAIL_RE.search(code)):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-ram-available-bytes",
                    f"os::{m.group(1)}() bypasses host-budget admission; use cuda::available_ram_above_floor() or injected HostSnapshot",
                )
            )
        if in_host_mem_info_banned and (m := RAW_HOST_MEM_INFO_RE.search(code)):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-ram-available-bytes",
                    "os::host_mem_info() in CUDA TU bypasses authoritative host-budget entrypoints; "
                    "use cuda::available_ram_above_floor() or os::ram_total_bytes()",
                )
            )
        if rel.startswith("src/") and ZERO_SHORTFALL_COLLAPSE_RE.search(code):
            out.append(
                Finding(
                    rel,
                    ln,
                    "zero-shortfall-collapse",
                    "shortfall_bytes.value_or(0) collapses unknown shortfall to 0; use value_or(1) or check optional explicitly",
                )
            )
        if STICKY_CUDA_ERR_RE.search(code) and not has_sticky_clear(lines, idx):
            out.append(Finding(rel, ln, "sticky-cuda-error", "!= cudaSuccess without cudaGetLastError() within 8 lines leaks sticky CUDA error"))
        if is_hot:
            if m := HOT_SYNC_ALLOC_RE.search(code):
                out.append(Finding(rel, ln, "hot-path-sync-alloc", f"{m.group(1)}() in hot-path file (use core/ semantic helpers)"))
            if "cudaEventSynchronize" in code and HOT_EVENT_SYNC_RE.search(code):
                out.append(Finding(rel, ln, "hot-event-sync", "cudaEventSynchronize() in hot-path file (use core/ semantic helpers)"))
            elif "sync" in code and HOT_DOT_SYNC_RE.search(code) and not in_device_body(ln):
                out.append(Finding(rel, ln, "hot-event-sync", "host event .sync()/.sync_noexcept() in hot-path file (use core/ semantic helpers)"))
            if rel not in LT_ALLOWED_FILES and LT_HEURISTIC_RE.search(code):
                out.append(Finding(rel, ln, "uncached-lt-heuristic", "cublasLtMatmulAlgoGetHeuristic() outside src/kernels/blas/blas.cpp"))
        if rel.startswith("src/serve/") and SERVE_ENV_LEAK_RE.search(code):
            out.append(
                Finding(
                    rel,
                    ln,
                    "serve-env-leak",
                    "M7_SERVE_ENV_LEAK: raw environment access in src/serve/ is forbidden (pass typed ServerOptions or use core/os/ helpers)",
                )
            )
        elif is_getenv_forbidden and HOT_GETENV_RE.search(code):
            out.append(Finding(rel, ln, "hot-getenv", "getenv() outside src/cli/, src/engine/options.cpp, or src/core/os/"))
        if is_kernel and STATIC_DEV_MAILBOX_RE.search(code):
            out.append(Finding(rel, ln, "static-device-mailbox", "mutable __device__ global mailbox (use caller Arena workspace)"))
        if is_pin and UNBOUNDED_PIN_RE.search(code):
            if not has_nearby(lines, idx, ("ram_available_bytes", "ram_total_bytes", "available_ram_above_floor", "host_mem_info", "budget", "try_pin", "try_map"), 25):
                out.append(Finding(rel, ln, "unbounded-pin", "Pinned/mapped host alloc without host-RAM budget check or cuda::try_pin()"))
        if is_pin and has_zero_headroom_pin(code):
            out.append(Finding(rel, ln, "zero-headroom-pin", "PinnedHost/try_pin/try_map with 0 headroom (use os::host_pin_headroom_bytes())"))
        if not rel.startswith("src/core/os/") and WIN32_NARROW_IO_RE.search(code):
            out.append(Finding(rel, ln, "win32-narrow-fopen-or-rename", "use os::open_file_write() / os::atomic_replace() instead of raw fopen/fs::rename"))
        if is_hot and (m := OPT_DATA_MEMCPY_RE.search(code)):
            ident = m.group(1)
            if ident != "this":
                guard = re.compile(
                    rf"(?:\bif\s*\(\s*!?\s*{re.escape(ident)}\b"
                    rf"|\b{re.escape(ident)}\s*\?"
                    rf"|\b{re.escape(ident)}\s*(?:\.|->)\s*(?:has_value|empty|size)\s*\("
                    rf"|\b{re.escape(ident)}\s*(?:==|!=)\s*(?:nullptr|std::nullopt)\b"
                    rf"|\bSEPPIA_CHECK\s*\([^;\n]*\b{re.escape(ident)}\b)"
                )
                if not any(guard.search(mk_lines[j]) for j in range(max(0, idx - 15), idx + 1)):
                    out.append(
                        Finding(
                            rel,
                            ln,
                            "unguarded-optional-data",
                            f"{ident}->data()/.value().data() read in memcpy/cudaMemcpy without nearby empty/null/has_value guard",
                        )
                    )
        if rel.startswith("src/spec/") and SPEC_UPWARD_INCLUDE_RE.search(no_comment):
            out.append(
                Finding(
                    rel,
                    ln,
                    "spec-upward-include",
                    f"forbidden upward include in src/spec/: {raw.strip()}",
                )
            )
        if rel.startswith("src/cuda/"):
            if CUDA_ML_INCLUDE_RE.search(no_comment):
                out.append(
                    Finding(
                        rel,
                        ln,
                        "cuda-ml-leak",
                        f"ML/model header leaked into Layer-1 src/cuda/: {raw.strip()}",
                    )
                )
            elif m := CUDA_ML_SYMBOL_RE.search(code):
                out.append(
                    Finding(
                        rel,
                        ln,
                        "cuda-ml-leak",
                        f"ML/model symbol '{m.group(0)}' leaked into Layer-1 src/cuda/",
                    )
                )
        if rel not in CAPTURE_MODE_ALLOWED_FILES and CAPTURE_MODE_EXCHANGE_RE.search(code):
            out.append(
                Finding(
                    rel,
                    ln,
                    "no-duplicate-capture-mode-guard",
                    "manual cudaThreadExchangeStreamCaptureMode() outside src/cuda/stream.h; use cuda::CaptureModeScope",
                )
            )
        if rel.startswith(STD_FUNCTION_ZERO_DIRS) and STD_FUNCTION_RE.search(code):
            out.append(
                Finding(
                    rel,
                    ln,
                    "std-function-budget",
                    f"std::function is banned in {rel} (use FunctionRef or a small virtual interface)",
                )
            )
        if m := NOTE_SHADOW_RE.search(no_comment):
            out.append(
                Finding(
                    rel,
                    ln,
                    "note-shadowing-perf-field",
                    f'perf note("{m.group(1)}", ...) shadows top-level [seppia:perf] field; use a typed recorder or suffixed tag (e.g. "{m.group(1)}_error")',
                )
            )
        if rel not in PERF_LOG_ALLOWED_FILES and RAW_PERF_LOG_RE.search(no_comment):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-seppia-perf-log",
                    "raw [seppia:perf] log outside src/core/perf.cpp; route through perf::state()",
                )
            )
        if rel not in UNCHECKED_JSON_PARSE_ALLOWED_FILES and UNCHECKED_JSON_PARSE_RE.search(code):
            out.append(
                Finding(
                    rel,
                    ln,
                    "unchecked-json-parse",
                    "raw nlohmann::json::parse() outside src/core/json.h; use parse::json_checked() or parse::try_json_checked()",
                )
            )
        if rel.startswith("src/models/") and (m := RAW_MOE_CHUNK_LIMIT_RE.search(code)):
            tok = m.group(1) or m.group(2)
            out.append(
                Finding(
                    rel,
                    ln,
                    "model-raw-moe-chunk-limit",
                    f"raw MoE decode limit '{tok}' in src/models/; use kernels::moe::decode_chunk_limit() / nn::MoE::decode_chunked()",
                )
            )
        if rel.startswith("src/models/") and rel != "src/models/common/stage.cpp":
            if REPACK_S8TC_CALL_RE.search(code):
                lo = max(0, idx - 16)
                window = "\n".join(mk_lines[lo : idx + 1])
                if PACK_Q4_0_CALL_RE.search(window):
                    out.append(
                        Finding(
                            rel,
                            ln,
                            "unchunked-s8tc-repack",
                            "unchunked pack_dense_to_q4_0() + repack_to_s8tc(); use pack_dense_to_q4_0_s8tc_chunked()",
                        )
                    )
                elif UNCHUNKED_STAGE_ARG_RE.search(code) or LOCAL_GPU_TMP_ALLOC_RE.search(
                    "\n".join(mk_lines[max(0, idx - 12) : idx])
                ):
                    out.append(
                        Finding(
                            rel,
                            ln,
                            "unchunked-s8tc-repack",
                            "unchunked repack_to_s8tc() on temp buffer; use model::upload_repack_s8tc_chunked()",
                        )
                    )
            elif SPLIT_Q8_0_CALL_RE.search(code) and (
                UNCHUNKED_STAGE_ARG_RE.search(code)
                or LOCAL_GPU_TMP_ALLOC_RE.search("\n".join(mk_lines[max(0, idx - 12) : idx]))
            ):
                out.append(
                    Finding(
                        rel,
                        ln,
                        "unchunked-s8tc-repack",
                        "unchunked split_q8_0() on temp buffer; use model::upload_split_q8_0_chunked()",
                    )
                )
    if rel.startswith("include/seppia/") and path.suffix == ".h":
        inc_sf_hits: list[int] = []
        inc_throw_hits: list[int] = []
        for idx in range(len(lines)):
            code_l = mk_lines[idx] if idx < len(mk_lines) else ""
            if not code_l.strip() or is_allowed(lines, idx):
                continue
            if STD_FUNCTION_RE.search(code_l):
                inc_sf_hits.append(idx + 1)
            if PUBLIC_HEADER_THROW_RE.search(code_l):
                inc_throw_hits.append(idx + 1)
        sf_cap = STD_FUNCTION_INCLUDE_ALLOWLIST.get(rel, 0)
        if len(inc_sf_hits) > sf_cap:
            for ln_hit in inc_sf_hits[sf_cap:]:
                out.append(
                    Finding(
                        rel,
                        ln_hit,
                        "std-function-budget",
                        f"std::function in public header '{rel}' exceeds allowlist ({sf_cap}); use FunctionRef",
                    )
                )
        throw_cap = PUBLIC_HEADER_THROW_ALLOWLIST.get(rel, 0)
        if len(inc_throw_hits) > throw_cap:
            for ln_hit in inc_throw_hits[throw_cap:]:
                out.append(
                    Finding(
                        rel,
                        ln_hit,
                        "no-public-header-throw-validator",
                        f"throw in public header '{rel}' exceeds allowlist ({throw_cap}); move validation out-of-line",
                    )
                )
    if model_leak_hits:
        cap = MODEL_LEAK_LEGACY_ALLOWLIST.get(rel, 0)
        if len(model_leak_hits) > cap:
            out.extend(model_leak_hits[cap:])
    out.extend(find_unchecked_cuda_calls(rel, masked, lines))
    if rel == "src/cuda/heap.cpp":
        for m in CHECK_DRIVER_RUNTIME_ERR_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(lines, ln - 1):
                out.append(
                    Finding(
                        rel,
                        ln,
                        "driver-error-non-device-error",
                        "check_driver() must throw seppia::DeviceError via cuda::check_driver(), not std::runtime_error",
                    )
                )
    if rel.startswith(("src/cuda/buffer.cpp", "src/cuda/heap.cpp", "src/models/common/")):
        for m in NOEXCEPT_DEVICE_GUARD_DEF_RE.finditer(masked):
            close = _matching_brace_end(masked, m.end() - 1)
            if close <= m.end():
                continue
            body = masked[m.end() : close]
            for gm in THROWING_DEVICE_GUARD_RE.finditer(body):
                ln = masked.count("\n", 0, m.end() + gm.start()) + 1
                if not is_allowed(lines, ln - 1):
                    out.append(
                        Finding(
                            rel,
                            ln,
                            "throwing-device-guard-in-noexcept",
                            "throwing cuda::DeviceGuard inside noexcept teardown; use cuda::NothrowDeviceGuard",
                        )
                    )
    if rel.startswith(RAW_OS_RAM_PAIR_DIRS) and rel != "src/core/os/mem.cpp":
        has_total = re.search(r"\bos::ram_total_bytes\s*\(", masked)
        has_avail = re.search(r"\bos::ram_available_bytes\s*\(", masked)
        if has_total and has_avail:
            ln = masked.count("\n", 0, has_avail.start()) + 1
            if not is_allowed(lines, ln - 1):
                out.append(
                    Finding(
                        rel,
                        ln,
                        "raw-os-ram-pair",
                        "both os::ram_total_bytes() and os::ram_available_bytes() called in same TU; use single atomic os::host_mem_info()",
                    )
                )
    out.extend(find_static_gpu_buffers(rel, masked, lines))
    out.extend(find_model_fastpath_hazards(rel, comment_free, masked, lines))
    out.extend(find_dispatch_monotonicity_hazards(rel, masked, lines, device_ranges=dev_spans))
    out.extend(find_memory_contract_hazards(rel, comment_free, masked, lines))
    out.extend(find_c3_kv_tier_hazards(rel, comment_free, masked, lines))
    out.extend(find_c1a_family_collapse_hazards(rel, comment_free, masked, lines))
    out.extend(find_c1b_spec_drafter_hazards(rel, comment_free, masked, lines))
    out.extend(find_alloc_inside_not_measuring(rel, masked, lines))
    return out


C1A_STEP_KEY_MANDATORY_FIELDS: tuple[str, ...] = (
    "bucket_rows",
    "bucket_slots",
    "head_kind",
    "step_kind",
    "kv_format",
    "flags",
    "kv_generation",
    "active_lora_hash",
    "edit_plan_hash",
    "device_index",
    "family_bits",
)
C1A_GRAPH_CACHE_TEMPLATE_RE = re.compile(r"\b(?:Basic)?GraphCache\s*<\s*([^,>]+)")
C1A_STEP_KEY_STRUCT_RE = re.compile(r"\bstruct\s+StepKey\b[^{;]*\{")
C1A_SPILL_WINDOW_RAW_RE = re.compile(
    r"\bspill_moe\s*(?:->|\.)\s*(?:begin_window|after_graph_launch)\s*\("
)
C1A_PAGEABLE_SLOT_PAGES_RE = re.compile(
    r"\bcudaMemcpyAsync\s*\([^;\n]*\bpage_ids\s*\.\s*data\s*\("
)
C1A_LOADER_DEVBUF_RE = re.compile(r"\b(?:cuda::)?DeviceBuffer\b")
C1A_SLEEP_BACKUP_RE = re.compile(r"\b(?:sleep_backup|remap_weight_pointers)\b")
C1A_CACHE_PREPARE_RE = re.compile(
    r"\b(?:step_graphs_|batch_graphs_|draft_graphs_|batch_draft_graphs_|batch_commit_graphs_|cache)\s*\.\s*prepare\s*\("
)
C1A_PREPARE_ALLOWED_FILES: frozenset[str] = frozenset({
    "src/cuda/graph_cache.h",
    "src/models/common/step.h",
    "src/models/common/step.cpp",
    "src/models/common/warm.h",
    "src/models/common/warm.cpp",
    "src/spec/dflash2/forward.cpp",
    "src/spec/mtp.h",
})


def find_c1a_family_collapse_hazards(
    rel: str,
    comment_free: str,
    masked: str,
    raw_lines: list[str],
) -> list[Finding]:
    """Enforce Wave C1-A family-collapse & graph-seal invariants."""
    _ = comment_free
    findings: list[Finding] = []
    parts = PurePosixPath(rel).parts
    is_family_file = len(parts) >= 4 and parts[0:2] == ("src", "models") and parts[2] != "common"
    is_drafter_file = is_family_file and (
        parts[3] in ("mtp", "dspark") or parts[-1] in ("mtp.h", "dspark.h")
    )

    for m in C1A_STEP_KEY_STRUCT_RE.finditer(masked):
        close = _matching_brace_end(masked, m.end() - 1)
        if close <= m.end():
            continue
        body = masked[m.end() : close]
        missing = [f for f in C1A_STEP_KEY_MANDATORY_FIELDS if not re.search(rf"\b{f}\b", body)]
        if missing:
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "step-key-incomplete",
                        f"struct StepKey missing mandatory field(s): {', '.join(missing)}",
                    )
                )

    if is_family_file and not is_drafter_file:
        for m in C1A_GRAPH_CACHE_TEMPLATE_RE.finditer(masked):
            key_ty = m.group(1).strip()
            if key_ty not in ("StepKey", "nn::StepKey", "seppia::nn::StepKey"):
                ln = masked.count("\n", 0, m.start()) + 1
                if not is_allowed(raw_lines, ln - 1):
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "step-key-incomplete",
                            f"GraphCache key '{key_ty}' bypasses canonical nn::StepKey",
                        )
                    )

    if not rel.startswith(("src/models/common/step.", "src/moe/")):
        for m in C1A_SPILL_WINDOW_RAW_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "spill-window-unguarded",
                        f"raw {m.group(0).strip()} outside spill::Window / src/models/common/step.*",
                    )
                )

    if rel.startswith("src/models/") and rel != "src/models/common/kv_lifecycle.cpp":
        for m in C1A_PAGEABLE_SLOT_PAGES_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "family-pageable-slot-pages",
                        "pageable cudaMemcpyAsync(..., page_ids.data(), ...); route through model::KvSlots::set_slot_pages()",
                    )
                )

    if is_family_file:
        if len(parts) == 4 and parts[3] == "load.cpp":
            for m in C1A_LOADER_DEVBUF_RE.finditer(masked):
                ln = masked.count("\n", 0, m.start()) + 1
                if not is_allowed(raw_lines, ln - 1):
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "loader-missing-drain",
                            "raw DeviceBuffer staging in family load.cpp; route through models::Loader RAII staging",
                        )
                    )
        for m in C1A_SLEEP_BACKUP_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "loader-missing-drain",
                        f"legacy '{m.group(0)}' sleep/pointer-remap path; use VA-invariant cuda::Heap park/wake",
                    )
                )

    if rel.startswith("src/models/") and rel not in C1A_PREPARE_ALLOWED_FILES:
        for m in C1A_CACHE_PREPARE_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "graph-live-capture-post-seal",
                        "direct GraphCache::prepare() outside model::warm_runtime_graphs() / step_graph helpers",
                    )
                )

    return findings


C1B_DEFERRED_UNPINNED_H2D_RE = re.compile(
    r"\bcudaMemcpyAsync\s*\([^;]*?"
    r"(?:&\s*[A-Za-z0-9_.*>\-\[\]]*pending_[A-Za-z0-9_]*|\bpending_[A-Za-z0-9_]*\s*\.\s*data\s*\()"
    r"[^;]*?cudaMemcpyHostToDevice"
)
C1B_STALE_SLOT_CAP_STR_RE = re.compile(
    r'"[^"\n]*(?:exceeded\s+16|>\s*16\s+slots?|max\s+16\s+slots?)[^"\n]*"',
    re.IGNORECASE,
)
C1B_STALE_SLOT_CAP_CMP_RE = re.compile(
    r"\b(?:active_slots|n_slots|slot_count|batch_slots)\s*>\s*16\b"
)
C1B_SLOT_CAP_SYM_RE = re.compile(r"\b(?:k_mtp_max_batch_slots|k_max_active_slots)\b")
C1B_SPARSE_SCRATCH_PROBE_RE = re.compile(
    r"\bfor\s*\(\s*(?:const\s+)?(?:int|int32_t|std::size_t|size_t)\s+[A-Za-z_]\w*\s*:\s*\{\s*"
    r"(?:1\s*,\s*2\s*,\s*4\s*,\s*8|8\s*,\s*16\s*,\s*32|1\s*,\s*4\s*,\s*8|2\s*,\s*4\s*,\s*8)\b"
    r"|(?:probe|scratch)[A-Za-z0-9_]*\s*(?:\[[^\]]*\])?\s*=\s*\{\s*"
    r"(?:1\s*,\s*2\s*,\s*4\s*,\s*8|8\s*,\s*16\s*,\s*32)\b"
)


def find_c1b_spec_drafter_hazards(
    rel: str,
    comment_free: str,
    masked: str,
    raw_lines: list[str],
) -> list[Finding]:
    """Enforce Wave C1-B speculative verify / MTP drafter invariants."""
    if not rel.startswith(("src/models/", "src/spec/")):
        return []
    findings: list[Finding] = []

    if rel != "src/models/common/pending_commits.cpp":
        for m in C1B_DEFERRED_UNPINNED_H2D_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "deferred-flush-unpinned-h2d",
                        "async H2D from pageable pending_* storage; route through models::PendingCommits pinned staging",
                    )
                )

    is_mtp_or_spec = ("/mtp/" in rel or "/spec/" in rel or rel.endswith("mtp.h"))
    has_slot_cap_sym = bool(C1B_SLOT_CAP_SYM_RE.search(masked))
    if is_mtp_or_spec or has_slot_cap_sym:
        for m in C1B_STALE_SLOT_CAP_STR_RE.finditer(comment_free):
            ln = comment_free.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "stale-slot-cap-literal",
                        "hardcoded 16-slot cap literal in diagnostic/note; format k_mtp_max_batch_slots / k_max_active_slots dynamically",
                    )
                )
        for m in C1B_STALE_SLOT_CAP_CMP_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "stale-slot-cap-literal",
                        f"hardcoded '{m.group(0)}' slot cap; compare against k_mtp_max_batch_slots / k_max_active_slots",
                    )
                )

    for m in C1B_SPARSE_SCRATCH_PROBE_RE.finditer(masked):
        ln = masked.count("\n", 0, m.start()) + 1
        if not is_allowed(raw_lines, ln - 1):
            findings.append(
                Finding(
                    rel,
                    ln,
                    "sparse-scratch-probe-list",
                    "hardcoded sparse scratch probe list (#631); use spec::mtp_kv_scratch_probe_tokens() or k_mtp_batch_slot_buckets",
                )
            )

    return findings


C3_UNMANAGED_PAGE_RELEASE_RE = re.compile(
    r"\bkv_pool_\.(?:release_slot|preempt_slot|trim_tail_pages|evict_cached_above|cow_page)\s*\("
)
C3_SCATTERED_INVALIDATE_FENCE_RE = re.compile(
    r"\b(?:flush_invalidated_kv_pages|invalidate_kv_pages)\s*\(|(?<!kv_state_\.)\bfence_park_reads\s*\("
)
C3_UNTRANSACTED_SHRINK_RE = re.compile(r"\bshrink_kv_pages\s*\(")
C3_LEGACY_PARALLEL_FSM_RE = re.compile(
    r"\b(?:SealCheckpoint|IdleSlot0|k_spill_id_bit|disk::OpenOptions)\b"
)
C3_WRITE_DIRECT_RE = re.compile(r"\bwrite_direct_file\s*\(")
C3_WRITE_BUFFERED_RE = re.compile(r"\bwrite_buffered_file\s*\(")
C3_ENOSPC_GUARD_RE = re.compile(r"\b(?:WriteStatus::enospc|IoErrorClass::enospc)\b")
C3_RAW_RENAME_RE = re.compile(r"(?:\bstd::filesystem|\bfs)::rename\s*\(|\bMoveFileExW\s*\(")
C3_TIER_DMA_ASYNC_RE = re.compile(
    r"\b(?:copy_spans_d2h|copy_spans_h2d|copy_spans_d2h_slice|copy_spans_h2d_slice|cudaMemcpy(?:2D)?Async)\s*\("
)
C3_DRAIN_GUARD_RE = re.compile(r"\b(?:StreamDrain|DrainGuard|StreamDrainGuard)\b")
C3_WAIT_SLOT_RE = re.compile(r"\bwait_slot_locked\s*\(")
C3_HOST_READ_SYNC_RE = re.compile(r"\b(?:restore_chunked|read_chunk|memcpy)\b")
C3_MAPPED_FILE_RE = re.compile(r"\b(?:os::)?MappedFile\b")
C3_ATOMIC_REPLACE_DEF_RE = re.compile(r"\batomic_replace\s*\([^)]*\)[^{;]*\{")


def _enclosing_func_slice(masked: str, pos: int) -> str:
    """Return the enclosing brace block around pos (walking out to top/class-level function body)."""
    n = len(masked)
    depth = 0
    best_open = -1
    i = pos
    while i >= 0:
        ch = masked[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                best_open = i
                # Keep walking if inside an inner block of a function; stop at class/namespace or top-level function.
                pre = masked[max(0, i - 160) : i].rstrip()
                if re.search(r"\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?(?:final\s*)?$", pre):
                    break
            else:
                depth -= 1
        i -= 1
    if best_open < 0:
        return masked
    end = _matching_brace_end(masked, best_open)
    return masked[best_open : end + 1] if end > best_open else masked[best_open:n]


def find_c3_kv_tier_hazards(
    rel: str,
    comment_free: str,
    masked: str,
    raw_lines: list[str],
) -> list[Finding]:
    """Enforce Wave C3 KV/tier state machine & crash-consistency invariants."""
    findings: list[Finding] = []
    mk_lines = masked.splitlines()

    if rel.startswith("src/engine/") and rel not in ("src/engine/kv_state.cpp", "src/engine/kv_state.h"):
        if not rel.startswith("src/engine/kv_pool"):
            for m in C3_UNMANAGED_PAGE_RELEASE_RE.finditer(masked):
                ln = masked.count("\n", 0, m.start()) + 1
                if not is_allowed(raw_lines, ln - 1):
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "kv-unmanaged-page-release",
                            f"direct {m.group(0).strip()} bypasses KvState managed reclaim",
                        )
                    )
        for m in C3_SCATTERED_INVALIDATE_FENCE_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "kv-scattered-invalidate-or-fence",
                        f"scattered {m.group(0).strip()} outside src/engine/kv_state.cpp",
                    )
                )
        for m in C3_UNTRANSACTED_SHRINK_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "kv-untransacted-vmm-shrink",
                        "direct shrink_kv_pages() call outside KvState::kv_shrink transaction",
                    )
                )

    if rel.startswith("src/"):
        for m in C3_LEGACY_PARALLEL_FSM_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "kv-legacy-parallel-fsm",
                        f"deleted legacy identifier '{m.group(0)}' reintroduced",
                    )
                )

    if rel.startswith("src/tier/"):
        for m in C3_WRITE_DIRECT_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            body = _enclosing_func_slice(masked, m.start())
            rel_start = body.find("write_direct_file")
            tail = body[rel_start:] if rel_start >= 0 else body
            mb = C3_WRITE_BUFFERED_RE.search(tail)
            if mb and not C3_ENOSPC_GUARD_RE.search(tail[: mb.start()]):
                buf_ln = masked.count("\n", 0, m.start() + mb.start()) + 1
                findings.append(
                    Finding(
                        rel,
                        buf_ln,
                        "tier-enospc-buffered-fallback",
                        "write_buffered_file() follows write_direct_file() without explicit WriteStatus::enospc guard",
                    )
                )

    if rel == "src/core/os/fs.cpp":
        for m in C3_ATOMIC_REPLACE_DEF_RE.finditer(masked):
            brace = m.end() - 1
            end = _matching_brace_end(masked, brace)
            body = masked[brace : end + 1] if end > brace else masked[brace:]
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                if "sync_parent_dir" not in body and "fsync(" not in body:
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "tier-atomic-replace-no-dir-fsync",
                            "os::atomic_replace() lacks sync_parent_dir()/fsync() parent directory durability",
                        )
                    )
    elif rel.startswith(("src/tier/", "src/models/")):
        for m in C3_RAW_RENAME_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "tier-atomic-replace-no-dir-fsync",
                        f"raw {m.group(0).strip()} in {rel}; route through os::atomic_replace()",
                    )
                )

    if rel.startswith("src/tier/") and rel != "src/tier/internal.h":
        for m in C3_TIER_DMA_ASYNC_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            body = _enclosing_func_slice(masked, m.start())
            if not C3_DRAIN_GUARD_RE.search(body):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "tier-dma-missing-drain-guard",
                        f"async DMA {m.group(0).strip()} in {rel} lacks cuda::StreamDrain guard in enclosing function",
                    )
                )

    if rel.startswith("src/tier/"):
        for m in C3_WAIT_SLOT_RE.finditer(masked):
            prefix = masked[max(0, m.start() - 32) : m.start()].rstrip()
            if re.search(r"\b(?:virtual|void)\s*$", prefix):
                continue
            ln = masked.count("\n", 0, m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            body = _enclosing_func_slice(masked, m.start())
            if C3_HOST_READ_SYNC_RE.search(body):
                if "requires_host_visible_sync" not in body or "sync_slot_locked" not in body:
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "tier-gpu-wait-before-host-read",
                            "wait_slot_locked() used on host-read path without requires_host_visible_sync -> sync_slot_locked branch",
                        )
                    )

    if rel == "src/tier/disk.cpp":
        for m in C3_MAPPED_FILE_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if not is_allowed(raw_lines, ln - 1):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "tier-mmap-mutable-cache",
                        "os::MappedFile banned in src/tier/disk.cpp (SIGBUS on concurrent truncation); use pread",
                    )
                )

    _ = (comment_free, mk_lines)
    return findings



SILENT_SKIP_CONTINUE_RE = re.compile(
    r"\bif\s*\(\s*!\s*[A-Za-z0-9_:]*supports_[A-Za-z0-9_]*\([^;{}]*\)\s*\)\s*(?:\{\s*)?continue\s*;"
)
SILENT_SKIP_L0_GUARD_RE = re.compile(
    r"(?<!else\s)\bif\s*\(\s*(?:(?:seppia::)?(?:kernels|dense|moe|attn|head|nn|gdn|norm|rope)::)+supports_[A-Za-z0-9_]*\([^;{}]*\)\s*\)\s*\{"
)
EXPECT_SUPPORTED_ASSERT_RE = re.compile(
    r"\b(?:expect_supported|SEPPIA_TEST_(?:EQ|CHECK)\s*\([^;\n]*supports_)"
)


def _matching_brace_end(text: str, open_pos: int) -> int:
    depth = 1
    i = open_pos + 1
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _matching_paren_end(text: str, open_pos: int) -> int:
    depth = 0
    for idx in range(open_pos, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


_IF_START_RE = re.compile(r"\bif\s*\(")
_NOT_MEASURING_COND_RE = re.compile(r"!\s*([A-Za-z_]\w*)\.is_measuring\s*\(\s*\)")


def find_alloc_inside_not_measuring(rel: str, masked: str, raw_lines: list[str]) -> list[Finding]:
    if not rel.startswith(("src/models/", "src/nn/")):
        return []
    if not rel.endswith((".cpp", ".cu", ".h", ".cuh")):
        return []
    findings: list[Finding] = []
    flagged: set[tuple[int, str]] = set()
    n = len(masked)
    for m_if in _IF_START_RE.finditer(masked):
        open_p = m_if.end() - 1
        close_p = _matching_paren_end(masked, open_p)
        if close_p < 0:
            continue
        cond = masked[open_p + 1 : close_p]
        m_ctx = _NOT_MEASURING_COND_RE.search(cond)
        if not m_ctx:
            continue
        ctx_var = m_ctx.group(1)
        pos = close_p + 1
        while pos < n and masked[pos].isspace():
            pos += 1
        if pos >= n:
            continue
        if masked[pos] == "{":
            body_end = _matching_brace_end(masked, pos)
            if body_end < 0:
                continue
            body_start = pos + 1
        else:
            body_start = pos
            pdepth = 0
            bdepth = 0
            body_end = pos
            while body_end < n:
                ch = masked[body_end]
                if ch == "(":
                    pdepth += 1
                elif ch == ")":
                    pdepth = max(0, pdepth - 1)
                elif ch == "{":
                    bdepth += 1
                elif ch == "}":
                    if bdepth == 0:
                        break
                    bdepth -= 1
                elif ch == ";" and pdepth == 0 and bdepth == 0:
                    body_end += 1
                    break
                body_end += 1
        alloc_re = re.compile(
            rf"\b{re.escape(ctx_var)}\.(alloc(?:_ws|_bytes|_aligned)?)\s*(?:<[^>]+>)?\s*\("
        )
        body = masked[body_start:body_end]
        for m_alloc in alloc_re.finditer(body):
            abs_pos = body_start + m_alloc.start()
            ln = masked.count("\n", 0, abs_pos) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            key = (ln, m_alloc.group(1))
            if key in flagged:
                continue
            flagged.add(key)
            findings.append(
                Finding(
                    rel,
                    ln,
                    "alloc-inside-not-measuring",
                    f"{ctx_var}.{m_alloc.group(1)}() guarded by !{ctx_var}.is_measuring(); "
                    "nn::Ctx::measure() will under-size scratch (Measure == Execute law)",
                )
            )
    return findings


def find_silent_skip_test_loops(rel: str, masked: str, raw_lines: list[str]) -> list[Finding]:
    """Detect silent `if (!supports_*(...)) continue;` or unasserted `if (supports_*(...)) {` in tests/."""
    if not rel.startswith("tests/"):
        return []
    mk_lines = masked.splitlines()
    findings: list[Finding] = []
    flagged_lines: set[int] = set()

    def has_expect_nearby(line_no: int) -> bool:
        lo = max(0, line_no - 7)
        hi = min(len(mk_lines), line_no + 3)
        return any(EXPECT_SUPPORTED_ASSERT_RE.search(mk_lines[j]) for j in range(lo, hi))

    for m in SILENT_SKIP_CONTINUE_RE.finditer(masked):
        ln = masked.count("\n", 0, m.start()) + 1
        if is_allowed(raw_lines, ln - 1) or has_expect_nearby(ln):
            continue
        flagged_lines.add(ln)
        findings.append(
            Finding(
                rel,
                ln,
                "silent-skip-test-loop",
                "silent `if (!supports_*(...)) continue;` in tests/ without explicit per-case "
                "`expect_supported` assertion (can hide unreachable dispatch regressions)",
            )
        )

    if rel.startswith("tests/l0/"):
        for m in SILENT_SKIP_L0_GUARD_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if ln in flagged_lines or is_allowed(raw_lines, ln - 1) or has_expect_nearby(ln):
                continue
            brace_pos = m.end() - 1
            close_pos = _matching_brace_end(masked, brace_pos)
            if close_pos >= 0:
                after = masked[close_pos + 1 :].lstrip()
                if after.startswith("else"):
                    continue
            flagged_lines.add(ln)
            findings.append(
                Finding(
                    rel,
                    ln,
                    "silent-skip-test-loop",
                    "silent `if (supports_*(...)) { ... }` in tests/l0/ without `else` or explicit "
                    "per-case `expect_supported` assertion",
                )
            )
    return findings


def _find_model_leak_line_hit(
    rel: str,
    ln: int,
    no_comment: str,
    is_text: bool,
    layer: str | None,
    leak_regexes: tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]] | None = None,
) -> Finding | None:
    pred_re, base_name_re, text_name_re = (
        leak_regexes if leak_regexes is not None else (MODEL_PRED_LEAK_RE, MODEL_NAME_LEAK_RE, TEXT_MODEL_NAME_LEAK_RE)
    )
    target = layer or (PurePosixPath(rel).parts[1] if len(PurePosixPath(rel).parts) > 1 else rel)
    if m := pred_re.search(no_comment):
        return Finding(rel, ln, "model-leak-identifier", f"model-specific predicate '{m.group(0).strip()}' in {target}")
    name_re = text_name_re if is_text else base_name_re
    if m := name_re.search(no_comment):
        return Finding(rel, ln, "model-leak-identifier", f"model-specific identifier/key '{m.group(1)}' in {target}")
    return None


def _count_model_leak_hits(
    rel: str,
    lines: list[str],
    cf_lines: list[str],
    mk_lines: list[str],
    leak_regexes: tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]] | None = None,
) -> int:
    if not is_model_leak_checked_file(rel):
        return 0
    is_text = rel.startswith(TEXT_DIRS)
    layer = layer_of(rel)
    count = 0
    for idx in range(len(lines)):
        code = mk_lines[idx] if idx < len(mk_lines) else ""
        if not code.strip() or is_allowed(lines, idx):
            continue
        nc = cf_lines[idx] if idx < len(cf_lines) else ""
        if _find_model_leak_line_hit(rel, idx + 1, nc, is_text, layer, leak_regexes) is not None:
            count += 1
    return count


def scan_tree(root: Path = ROOT, check_stale_allowlists: bool | None = None) -> tuple[list[Finding], dict[str, int]]:
    counts = {
        "kernel_files": 0,
        "nn_files": 0,
        "text_files": 0,
        "common_files": 0,
        "family_files": 0,
        "hot_files": 0,
        "pin_files": 0,
    }
    scan_roots = (root / "src", root / "include")
    files: list[tuple[Path, str]] = []
    funcs_by_file: dict[str, list[CudaFunc]] = {}
    cf_by_file: dict[str, str] = {}
    masked_by_file: dict[str, str] = {}
    raw_lines_by_file: dict[str, list[str]] = {}

    for scan_root in scan_roots:
        if not scan_root.is_dir():
            continue
        for path in sorted(scan_root.rglob("*")):
            if path.suffix not in {".cpp", ".cu", ".h", ".cuh"} or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            files.append((path, rel))
            text = path.read_text(encoding="utf-8", errors="replace")
            cf, mk = strip_comments_and_mask(text)
            cf_by_file[rel] = cf
            masked_by_file[rel] = mk
            raw_lines_by_file[rel] = text.splitlines()
            if path.suffix in {".cu", ".cuh"}:
                funcs_by_file[rel] = index_cuda_functions(cf, mk)

    wait_by_file, wait_global = resolve_pdl_waits(funcs_by_file)
    globals_by_name: dict[str, list[str]] = {}
    for rel_f, fns_f in funcs_by_file.items():
        for fn in fns_f:
            if fn.kind == "__global__":
                globals_by_name.setdefault(fn.name, []).append(rel_f)
    pdl_globals: set[tuple[str, str]] = set()
    leak_regexes = build_model_leak_regexes(root)

    host_target_files = _load_host_target_files(root)
    findings: list[Finding] = []
    for path, rel in files:
        if rel.startswith("src/kernels/"):
            counts["kernel_files"] += 1
        if rel.startswith("src/nn/"):
            counts["nn_files"] += 1
        if rel.startswith("src/text/"):
            counts["text_files"] += 1
        if rel.startswith(COMMON_MODELS_DIR):
            counts["common_files"] += 1
        parts = Path(rel).parts
        if len(parts) >= 4 and parts[0:2] == ("src", "models") and parts[2] != "common":
            counts["family_files"] += 1
        if rel.startswith(HOT_DIRS):
            counts["hot_files"] += 1
        if rel.startswith(PIN_DIRS):
            counts["pin_files"] += 1

        dev_spans = [(fn.start_line, fn.end_line) for fn in funcs_by_file.get(rel, ())]
        findings.extend(
            scan_file(
                path,
                root=root,
                device_ranges=dev_spans,
                lines=raw_lines_by_file.get(rel),
                comment_free=cf_by_file.get(rel),
                masked=masked_by_file.get(rel),
                host_target_files=host_target_files,
                leak_regexes=leak_regexes,
            )
        )

        if path.suffix in {".cu", ".cuh"}:
            findings.extend(
                find_cuda_kernel_hazards(
                    rel,
                    funcs_by_file[rel],
                    cf_by_file[rel],
                    masked_by_file[rel],
                    raw_lines_by_file[rel],
                )
            )
            findings.extend(
                find_msvc_nested_lambda_captures(
                    rel, masked_by_file[rel], raw_lines_by_file[rel], device_ranges=dev_spans
                )
            )
        findings.extend(
            find_c4_sync_and_numerics_hazards(
                rel,
                funcs_by_file.get(rel, []),
                cf_by_file[rel],
                masked_by_file[rel],
                raw_lines_by_file[rel],
                all_funcs_by_file=funcs_by_file,
            )
        )

        if (
            path.suffix in {".cu", ".cuh"}
            and rel
            not in {
                "src/kernels/common/pdl.cuh",
                "src/kernels/common/sync.cuh",
                "src/kernels/dense/reduce.cuh",
                "src/models/inkling2/kernels/draft/device.cuh",
            }
            and PDL_LAUNCH_RE.search(masked_by_file[rel])
        ):
            raw_lines = raw_lines_by_file[rel]
            masked_lines = masked_by_file[rel].splitlines()
            for callee, start_ln, end_ln, args in parse_pdl_launch_calls(masked_by_file[rel]):
                if any(is_allowed(raw_lines, ln - 1) for ln in range(start_ln, end_ln + 1)):
                    continue
                _, enable_idx = PDL_LAUNCH_SPECS[callee]
                if re.fullmatch(r"(?:false|0)", args[enable_idx].strip()):
                    continue
                kname = extract_kernel_name(args[0])
                resolved = resolve_local_kernel_alias(masked_lines, start_ln, kname)
                if resolved != kname:
                    kname = resolved
                has_wait = wait_by_file.get((rel, kname), wait_global.get(kname, False))
                cands = globals_by_name.get(kname, [])
                if rel in cands:
                    pdl_globals.add((rel, kname))
                else:
                    cuh_cands = [r for r in cands if r.endswith(".cuh")]
                    for r in cuh_cands or cands:
                        pdl_globals.add((r, kname))
                if not has_wait:
                    findings.append(
                        Finding(
                            rel,
                            start_ln,
                            "pdl-missing-wait",
                            f"{callee}({kname}, ...) enables PDL but kernel lacks pdl_wait()/pdl_wait_fenced()",
                        )
                    )

    for rel, fns in sorted(funcs_by_file.items()):
        if rel in {"src/kernels/common/pdl.cuh", "src/kernels/common/l2.cuh"}:
            continue
        pdl_in_file = [fn for fn in fns if fn.kind == "__global__" and (rel, fn.name) in pdl_globals]
        if not pdl_in_file:
            continue
        dev_by_name: dict[str, list[CudaFunc]] = {}
        for fn in fns:
            if fn.kind == "__device__":
                dev_by_name.setdefault(fn.name, []).append(fn)
        checked: list[CudaFunc] = list(pdl_in_file)
        seen_dev: set[str] = set()
        queue: set[str] = set()
        for fn in pdl_in_file:
            queue |= fn.callees
        while queue:
            dname = queue.pop()
            if dname in seen_dev or dname not in dev_by_name:
                continue
            seen_dev.add(dname)
            for dfn in dev_by_name[dname]:
                checked.append(dfn)
                queue |= dfn.callees
        mk_lines = masked_by_file[rel].splitlines()
        raw_lines = raw_lines_by_file[rel]
        seen_lines: set[int] = set()
        for fn in checked:
            for ln in range(fn.start_line, fn.end_line + 1):
                if ln in seen_lines or ln - 1 >= len(mk_lines):
                    continue
                if is_allowed(raw_lines, ln - 1):
                    continue
                if m := PDL_NONCOHERENT_LDG_RE.search(mk_lines[ln - 1]):
                    seen_lines.add(ln)
                    findings.append(
                        Finding(
                            rel,
                            ln,
                            "pdl-noncoherent-ldg",
                            f"{m.group(1)}() inside PDL-launched {fn.kind} {fn.name}(); "
                            "use pdl_load_gpu_relaxed_* for mutable inter-kernel buffers or "
                            "ld_ro_weight_* for immutable weights",
                        )
                    )
    findings.extend(find_family_tree_hazards(masked_by_file, raw_lines_by_file))
    findings.extend(find_drafter_clear_caches_hazards(masked_by_file, raw_lines_by_file))
    findings.extend(find_graph_clear_hazards(masked_by_file, raw_lines_by_file))
    findings.extend(find_fatal_cuda_error_completeness(masked_by_file, raw_lines_by_file))
    src_std_fn_hits: list[tuple[str, int]] = []
    for _, rel in files:
        if not rel.startswith("src/"):
            continue
        raw_l = raw_lines_by_file[rel]
        for idx, code_l in enumerate(masked_by_file[rel].split("\n")):
            if not code_l.strip() or is_allowed(raw_l, idx):
                continue
            for _ in STD_FUNCTION_RE.finditer(code_l):
                src_std_fn_hits.append((rel, idx + 1))
    if len(src_std_fn_hits) > STD_FUNCTION_SRC_BUDGET:
        overflow_rel, overflow_ln = src_std_fn_hits[STD_FUNCTION_SRC_BUDGET]
        findings.append(
            Finding(
                overflow_rel,
                overflow_ln,
                "std-function-budget",
                f"repo-wide src/ std::function count ({len(src_std_fn_hits)}) exceeds budget ({STD_FUNCTION_SRC_BUDGET})",
            )
        )
    tests_root = root / "tests"
    if tests_root.is_dir():
        for path in sorted(tests_root.rglob("*")):
            if path.suffix not in {".cpp", ".cu", ".h", ".cuh"} or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            _, mk = strip_comments_and_mask(text)
            raw_test_lines = text.splitlines()
            findings.extend(find_silent_skip_test_loops(rel, mk, raw_test_lines))
            if rel.startswith("tests/cpu/mem/"):
                for m_slack in CONSERVATION_SLACK_RE.finditer(mk):
                    ln = mk.count("\n", 0, m_slack.start()) + 1
                    if not is_allowed(raw_test_lines, ln - 1):
                        findings.append(
                            Finding(
                                rel,
                                ln,
                                "conservation-slack-ban",
                                "artificial +64 GiB conservation slack in GPU memory planner test; assert exact headroom bound",
                            )
                        )
    check_stale = check_stale_allowlists if check_stale_allowlists is not None else (root.resolve() == ROOT)
    if check_stale:
        scanned_rels = {rel for _, rel in files}
        for allow_rel in sorted(MODEL_LEAK_LEGACY_ALLOWLIST):
            if allow_rel not in scanned_rels:
                findings.append(
                    Finding(
                        allow_rel,
                        1,
                        "stale-model-leak-allowlist",
                        "deleted/renamed file still listed in MODEL_LEAK_LEGACY_ALLOWLIST; remove stale entry",
                    )
                )
            else:
                hits = _count_model_leak_hits(
                    allow_rel,
                    raw_lines_by_file[allow_rel],
                    cf_by_file[allow_rel].split("\n"),
                    masked_by_file[allow_rel].split("\n"),
                    leak_regexes=leak_regexes,
                )
                if hits == 0:
                    findings.append(
                        Finding(
                            allow_rel,
                            1,
                            "stale-model-leak-allowlist",
                            "file now has 0 model-leak-identifier hits; remove stale entry from MODEL_LEAK_LEGACY_ALLOWLIST",
                        )
                    )
        for allow_rel in sorted(STATIC_GPU_BUFFER_LEGACY_ALLOWLIST):
            if allow_rel not in scanned_rels:
                findings.append(
                    Finding(
                        allow_rel,
                        1,
                        "stale-static-gpu-buffer-allowlist",
                        "deleted/renamed file still listed in STATIC_GPU_BUFFER_LEGACY_ALLOWLIST; remove stale entry",
                    )
                )
            else:
                hits = _count_static_gpu_buffer_hits(
                    allow_rel, masked_by_file[allow_rel], raw_lines_by_file[allow_rel]
                )
                if hits == 0:
                    findings.append(
                        Finding(
                            allow_rel,
                            1,
                            "stale-static-gpu-buffer-allowlist",
                            "file now has 0 static-gpu-buffer hits; remove stale entry from STATIC_GPU_BUFFER_LEGACY_ALLOWLIST",
                        )
                    )
    return findings, counts


def print_findings(findings: list[Finding], header: str) -> None:
    print(f"{header}: {len(findings)} violation(s)")
    for rule, count in sorted(Counter(f.rule for f in findings).items()):
        print(f"  - {rule}: {count}")
    if findings:
        print("By file:")
        for fname, count in sorted(Counter(f.file for f in findings).items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  - {fname}: {count}")
    for f in findings:
        print(f"{f.file}:{f.line}: [{f.rule}] {f.message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static performance & correctness linter for seppia")
    parser.add_argument("--root", default=None, help="Repository root to scan (default: repo containing this script)")
    parser.add_argument("--report", action="store_true", help="Print full breakdown by rule & file and exit 0")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) on any violation (default)")
    args = parser.parse_args(argv)
    scan_root = Path(args.root).resolve() if args.root else ROOT
    findings, counts = scan_tree(scan_root)
    missing = [k for k, v in counts.items() if v == 0]
    if missing:
        print(f"perf-lint SELF-CHECK FAILED: empty category counts: {missing} (counts={counts})", file=sys.stderr)
        return 1
    if args.report and not args.strict:
        print_findings(findings, "perf-lint report")
        return 0
    if findings:
        print_findings(findings, "perf-lint FAILED")
        print("\nUse core/ semantic helpers or justify irreducible raw barriers with `// perf-lint-ok: <reason>`.")
        return 1
    print(f"perf-lint OK (0 violations; {counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
