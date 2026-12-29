#!/usr/bin/env python3
"""Verify x86-64 multi-ISA isolation across spill object files and linked binaries.

Enforces three invariants on Linux ELF x86-64 builds:
1. Zero weak/COMDAT executable symbols (STB_WEAK) in ISA-elevated spill .o files,
   preventing linker COMDAT selection from leaking AVX2/VNNI/EVEX code into lower-ISA callers.
2. Per-object x86-64 prefix/opcode ceilings (scalar: no VEX/EVEX; avx2: no VNNI/EVEX;
   avx2_vnni: no EVEX; avx512: no BF16/VBMI outside *bf16* functions).
3. Linked-binary call/function-pointer reachability from each ISA entrypoint obeys
   its exact ISA ceiling.
"""

from __future__ import annotations

import argparse
import platform
import re
import shutil
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

LEGACY_PREFIXES = frozenset({"66", "67", "f0", "f2", "f3", "2e", "3e", "26", "36", "64", "65"})

BF16_VBMI_RE = re.compile(r"\b(?:vdpbf16ps|vcvtne\w*|vpermb|vpermt2b|vpermi2b)\b")
FUNC_HDR_RE = re.compile(r"^([0-9a-f]+)\s+<(.+)>:$")
INSN_RE = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s)+)\s*(.*)$")
BRANCH_TARGET_RE = re.compile(r"\b(?:call|jmp|j[a-z]{1,3})\s+([0-9a-f]+)\s+<")
RIP_REF_RE = re.compile(r"#\s*([0-9a-f]+)\s+<")

SPILL_OBJ_REL = Path("CMakeFiles/seppia_models_common_host.dir/src/models/common/spill")
CANDIDATE_LINKED_BINS: tuple[str, ...] = ("test_models_spill_all_quants", "test_spill_moe_host", "seppia")

SPILL_OBJ_POLICIES: dict[str, dict[str, object]] = {
    "cpu.cpp.o": {"tier": "scalar", "ban_weak_text": False, "global_tag": None},
    "quant_scalar.cpp.o": {"tier": "scalar", "ban_weak_text": False, "global_tag": None},
    "avx2.cpp.o": {"tier": "avx2", "ban_weak_text": True, "global_tag": "avx2"},
    "quant_avx2.cpp.o": {"tier": "avx2", "ban_weak_text": True, "global_tag": "avx2"},
    "avx2_vnni.cpp.o": {"tier": "avx2_vnni", "ban_weak_text": True, "global_tag": "vnni"},
    "avx512.cpp.o": {"tier": "avx512", "ban_weak_text": True, "global_tag": "avx512"},
    "quant_avx512.cpp.o": {"tier": "avx512", "ban_weak_text": True, "global_tag": "avx512"},
}

TIER_FORBIDDEN_CLASSES: dict[str, frozenset[str]] = {
    "scalar": frozenset({"vex", "vex_vnni", "evex", "bf16_vbmi"}),
    "avx2": frozenset({"vex_vnni", "evex", "bf16_vbmi"}),
    "avx2_vnni": frozenset({"evex", "bf16_vbmi"}),
    "avx512": frozenset({"bf16_vbmi"}),
}

CLASS_SEVERITY: dict[str, int] = {
    "scalar": 0,
    "vex": 1,
    "vex_vnni": 2,
    "evex": 3,
    "bf16_vbmi": 4,
}

LINKED_TIER_ROOTS: dict[str, tuple[str, ...]] = {
    "scalar": (
        "seppia::models::detail::quant::matvec_scalar(",
        "seppia::models::detail::quant::quantize_row_q8_0_scalar(",
        "seppia::models::detail::quant::quantize_row_q8_k_scalar(",
        "seppia::models::detail::quant::fwht128_row_scalar(",
        "seppia::models::detail::mxfp4_matvec_scalar_f32(",
        "seppia::models::detail::mxfp4_matvec_scalar_bf16(",
    ),
    "avx2": (
        "seppia::models::detail::quant::matvec_avx2(",
        "seppia::models::detail::quant::quantize_row_q8_0_avx2(",
        "seppia::models::detail::quant::quantize_row_q8_k_avx2(",
        "seppia::models::detail::quant::fwht128_row_avx2(",
        "seppia::models::detail::mxfp4_matvec_avx2(",
        "seppia::models::detail::eval_up_act_row_avx2(",
    ),
    "avx2_vnni": (
        "seppia::models::detail::quant::matvec_vnni(",
    ),
    "avx512": (
        "seppia::models::detail::quant::matvec_avx512(",
        "seppia::models::detail::quant::quantize_row_q8_0_avx512(",
        "seppia::models::detail::quant::quantize_row_q8_k_avx512(",
        "seppia::models::detail::quant::fwht128_row_avx512(",
        "seppia::models::detail::mxfp4_matvec_avx512_f32(",
        "seppia::models::detail::fused_sqrelu_mxfp4_col_g32_avx512_f32(",
    ),
}


@dataclass
class DisasmFunc:
    addr: int
    name: str
    insns: list[tuple[int, str, str]] = field(default_factory=list)
    callees: set[int] = field(default_factory=set)


def classify_x86_insn(hex_bytes: str, asm: str) -> str:
    """Classify an x86-64 instruction from its raw prefix bytes and mnemonic."""
    asm_stripped = asm.strip()
    if not asm_stripped:
        return "cont"
    if asm_stripped.startswith("."):
        return "scalar"
    if BF16_VBMI_RE.search(asm_stripped):
        return "bf16_vbmi"
    bs = hex_bytes.strip().split()
    idx = 0
    while idx < len(bs) and bs[idx] in LEGACY_PREFIXES:
        idx += 1
    if idx >= len(bs):
        return "scalar"
    lead = bs[idx]
    if lead == "62":
        return "evex"
    if lead in ("c4", "c5"):
        if "vpdpbusd" in asm_stripped:
            return "vex_vnni"
        return "vex"
    return "scalar"


def parse_objdump(text: str) -> dict[int, DisasmFunc]:
    """Parse `objdump -d -C --insn-width=16` output into functions and outgoing edges."""
    funcs: dict[int, DisasmFunc] = {}
    cur: DisasmFunc | None = None
    for line in text.splitlines():
        hm = FUNC_HDR_RE.match(line)
        if hm:
            addr = int(hm.group(1), 16)
            name = hm.group(2)
            cur = DisasmFunc(addr=addr, name=name)
            funcs[addr] = cur
            continue
        if cur is None:
            continue
        im = INSN_RE.match(line)
        if not im:
            continue
        iaddr = int(im.group(1), 16)
        raw = im.group(2)
        asm = im.group(3).strip()
        if not asm:
            continue
        cur.insns.append((iaddr, raw, asm))
        bm = BRANCH_TARGET_RE.search(asm)
        if bm:
            cur.callees.add(int(bm.group(1), 16))
        rm = RIP_REF_RE.search(asm)
        if rm:
            cur.callees.add(int(rm.group(1), 16))
    return funcs


def check_nm_symbols(nm_text: str, obj_name: str, ban_weak_text: bool, global_tag: str | None) -> list[str]:
    """Check `nm --defined-only -C` output for weak COMDAT code symbols and untagged globals."""
    errors: list[str] = []
    for line in nm_text.splitlines():
        parts = line.split(None, 2)
        if len(parts) != 3:
            continue
        _, sym_type, sym_name = parts
        if ban_weak_text and sym_type in ("W", "w"):
            errors.append(f"{obj_name}: forbidden weak COMDAT symbol ({sym_type}): {sym_name}")
        if global_tag and sym_type == "T":
            if global_tag not in sym_name.lower():
                errors.append(
                    f"{obj_name}: global text symbol missing ISA tag '{global_tag}': {sym_name}"
                )
    return errors


def _worst_forbidden(
    insns: list[tuple[int, str, str]], forbidden: frozenset[str], allow_bf16: bool = False
) -> tuple[int, str, str] | None:
    worst: tuple[int, str, str] | None = None
    worst_sev = -1
    for iaddr, raw, asm in insns:
        cls = classify_x86_insn(raw, asm)
        if cls == "bf16_vbmi" and allow_bf16:
            continue
        if cls in forbidden:
            sev = CLASS_SEVERITY[cls]
            if sev > worst_sev:
                worst = (iaddr, cls, asm)
                worst_sev = sev
    return worst


def check_object_disasm(objdump_text: str, obj_name: str, tier: str) -> list[str]:
    """Check every instruction in an object file against its ISA tier ceiling."""
    forbidden = TIER_FORBIDDEN_CLASSES[tier]
    funcs = parse_objdump(objdump_text)
    if not funcs:
        return [f"{obj_name} [{tier}]: 0 functions disassembled (empty or stripped object)"]
    errors: list[str] = []
    for fn in funcs.values():
        allow_bf16 = tier == "avx512" and "bf16" in fn.name.lower()
        hit = _worst_forbidden(fn.insns, forbidden, allow_bf16=allow_bf16)
        if hit is not None:
            iaddr, cls, asm = hit
            errors.append(
                f"{obj_name} [{tier}] {fn.name} @0x{iaddr:x}: forbidden {cls} insn: {asm}"
            )
    return errors


def check_linked_disasm(objdump_text: str, bin_name: str) -> tuple[list[str], int]:
    """Verify call-graph-reachable ISA ceilings from every spill entrypoint in a linked binary."""
    funcs = parse_objdump(objdump_text)
    errors: list[str] = []
    roots_checked = 0

    for tier, root_prefixes in LINKED_TIER_ROOTS.items():
        forbidden = TIER_FORBIDDEN_CLASSES[tier]
        queue: deque[tuple[int, str]] = deque()
        visited: set[int] = set()
        tier_roots = 0

        for addr, fn in funcs.items():
            if any(fn.name.startswith(pref) for pref in root_prefixes):
                roots_checked += 1
                tier_roots += 1
                if addr not in visited:
                    visited.add(addr)
                    queue.append((addr, fn.name))

        if tier_roots == 0:
            errors.append(f"{bin_name} [{tier}]: 0 spill ISA entrypoints found for tier '{tier}'")
            continue

        while queue:
            addr, via = queue.popleft()
            fn = funcs[addr]
            hit = _worst_forbidden(fn.insns, forbidden)
            if hit is not None:
                iaddr, cls, asm = hit
                errors.append(
                    f"{bin_name} [{tier}] reachable from {via} -> {fn.name} "
                    f"@0x{iaddr:x}: forbidden {cls} insn: {asm}"
                )
            for target in fn.callees:
                if target not in funcs or target in visited:
                    continue
                target_fn = funcs[target]
                if "@plt" in target_fn.name:
                    continue
                if tier == "avx512" and "bf16" in target_fn.name.lower():
                    continue
                visited.add(target)
                queue.append((target, via))

    return errors, roots_checked


def _run_tool(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True, errors="replace")


def check_build(build_dir: Path, explicit_bins: list[Path] | None = None) -> list[str]:
    """Run all ISA-isolation checks against a CMake build directory."""
    errors: list[str] = []
    spill_obj_dir = (
        build_dir / "CMakeFiles" / "seppia_models_common_host.dir" / "src" / "models" / "common" / "spill"
    )
    if not spill_obj_dir.is_dir():
        return [f"missing spill object directory: {spill_obj_dir}"]

    for obj_name, policy in SPILL_OBJ_POLICIES.items():
        obj_path = spill_obj_dir / obj_name
        if not obj_path.is_file():
            errors.append(f"missing spill object file: {obj_path}")
            continue
        nm_out = _run_tool(["nm", "--defined-only", "-C", str(obj_path)])
        errors.extend(
            check_nm_symbols(
                nm_out,
                obj_name,
                bool(policy["ban_weak_text"]),
                policy["global_tag"] if isinstance(policy["global_tag"], str) else None,
            )
        )
        od_out = _run_tool(["objdump", "-d", "-C", "--insn-width=16", str(obj_path)])
        errors.extend(check_object_disasm(od_out, obj_name, str(policy["tier"])))

    bins: list[Path] = []
    if explicit_bins:
        bins = list(explicit_bins)
    else:
        for cand in CANDIDATE_LINKED_BINS:
            p = build_dir / cand
            if p.is_file():
                bins.append(p)

    if not bins:
        errors.append(f"no linked spill binary found in {build_dir}")
    else:
        for bpath in bins:
            if not bpath.is_file():
                errors.append(f"missing linked binary: {bpath}")
                continue
            od_out = _run_tool(["objdump", "-d", "-C", "--insn-width=16", str(bpath)])
            bin_errs, roots_checked = check_linked_disasm(od_out, bpath.name)
            errors.extend(bin_errs)
            if roots_checked == 0:
                errors.append(f"{bpath.name}: 0 spill ISA entrypoints found in linked binary")

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify x86-64 multi-ISA isolation on spill .o files and binaries")
    ap.add_argument("--build", required=True, help="CMake build directory")
    ap.add_argument("--bin", action="append", default=None, help="Explicit linked binary path(s) to inspect")
    args = ap.parse_args(argv)

    if not sys.platform.startswith("linux") or platform.machine().lower() not in ("x86_64", "amd64"):
        print("check_isa_isolation: skipped (Linux x86-64 ELF only)")
        return 0
    if not shutil.which("objdump") or not shutil.which("nm"):
        print("check_isa_isolation: FAILED (missing objdump or nm)", file=sys.stderr)
        return 1

    build_dir = Path(args.build).resolve()
    explicit_bins = [Path(b).resolve() for b in args.bin] if args.bin else None
    errors = check_build(build_dir, explicit_bins)
    if errors:
        print(f"check_isa_isolation: FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"check_isa_isolation: OK ({build_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
