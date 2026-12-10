#!/usr/bin/env python3
"""Law 4 Zero-Spill Gate (cuobjdump --dump-resource-usage + --dump-sass)."""

from __future__ import annotations

import argparse, concurrent.futures, json, os, re, shutil, subprocess, sys
from pathlib import Path

ARCH_RE = re.compile(r"^\s*(?:arch\s*=\s*|code for\s+)(sm_\w+)\s*$")
RES_FUNC_RE = re.compile(r"^\s*Function\s+([^\s:]+)\s*:\s*$")
RES_LINE_RE = re.compile(r"REG:(\d+).*?STACK:(\d+).*?SHARED:(\d+).*?LOCAL:(\d+)")
SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
SASS_OP_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)")

COLD_ALLOWLIST = (
    "calibrate_", "hessian_", "gptq", "quantize_weight", "dequantize_weight",
    "quantize_residual_weight", "add_dequant_residual_weight", "quantize_res_err",
    "eval_weight_mse", "eval_act_mse", "quantize_w4", "pack_weight_scales",
    "unpack_weight_scales", "fold_smooth", "build_rope", "stream_read_f4",
    "stream_copy_f4", "fill_pattern_u32", "fill_bf16_small", "fill_f16_small",
    "fill_f32_const", "fill_identity_i32", "fill_small", "test_",
)


def find_tool(name: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for cand in (shutil.which(name), f"/usr/local/cuda/bin/{name}", f"/usr/bin/{name}"):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"Required tool '{name}' not found in PATH or /usr/local/cuda/bin")


def discover_targets(paths: list[str], include_tests: bool) -> list[Path]:
    out: dict[Path, None] = {}
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {raw}")
        for c in ([p] if p.is_file() else sorted(p.rglob("*.cu.o"))):
            if not p.is_file() and not include_tests and ("/test_" in c.as_posix() or "CMakeFiles/test_" in c.as_posix()):
                continue
            out[c.resolve()] = None
    return list(out)


def parse_resource_usage(text: str) -> dict[tuple[str, str], tuple[int, int, int, int]]:
    res, arch, fn = {}, "unknown", None
    for line in text.splitlines():
        if m := ARCH_RE.match(line):
            arch, fn = m.group(1), None
        elif m := RES_FUNC_RE.match(line):
            fn = m.group(1)
        elif fn is not None and (m := RES_LINE_RE.search(line)):
            regs, stack, smem, local = (int(m.group(i)) for i in range(1, 5))
            res[(arch, fn)], fn = (regs, smem, stack, local), None
    return res


def parse_sass_spills(text: str) -> dict[tuple[str, str], tuple[int, int]]:
    counts: dict[tuple[str, str], list[int]] = {}
    arch, fn = "unknown", None
    for line in text.splitlines():
        if m := ARCH_RE.match(line):
            arch, fn = m.group(1), None
        elif m := SASS_FUNC_RE.match(line):
            fn = m.group(1)
            counts.setdefault((arch, fn), [0, 0])
        elif fn is not None and (m := SASS_OP_RE.search(line)):
            root = m.group(1).split(".", 1)[0]
            if root in ("STL", "LDL"):
                counts[(arch, fn)][root == "LDL"] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


def inspect_file(cuobjdump: str, path: Path, base_dir: Path | None) -> list[tuple]:
    rel = str(path.relative_to(base_dir)) if base_dir and path.is_relative_to(base_dir) else path.name
    res_p = subprocess.run([cuobjdump, "--dump-resource-usage", str(path)], capture_output=True, text=True)
    if res_p.returncode != 0 and not res_p.stdout:
        return []
    res_map = parse_resource_usage(res_p.stdout)
    sass_p = subprocess.run([cuobjdump, "--dump-sass", str(path)], capture_output=True, text=True)
    sass_map = parse_sass_spills(sass_p.stdout) if sass_p.stdout else {}
    return [
        (rel, arch, fn, *res_map.get((arch, fn), (0, 0, 0, 0)), *sass_map.get((arch, fn), (0, 0)))
        for arch, fn in sorted(res_map.keys() | sass_map.keys())
    ]


def demangle_batch(symbols: list[str]) -> dict[str, str]:
    unique, cppfilt = sorted(set(symbols)), shutil.which("c++filt")
    if not unique or not cppfilt:
        return {s: s for s in unique}
    p = subprocess.run([cppfilt], input="\n".join(unique) + "\n", capture_output=True, text=True)
    lines = p.stdout.splitlines() if p.returncode == 0 else []
    return dict(zip(unique, lines)) if len(lines) == len(unique) else {s: s for s in unique}


def shorten_symbol(name: str) -> str:
    clean = re.sub(r"_GLOBAL__N_[A-Za-z0-9_]+::", "", name.replace("(anonymous namespace)::", ""))
    depth = 0
    for i, ch in enumerate(clean):
        depth += (ch == "<") - (ch == ">" and depth > 0)
        if ch == "(" and depth == 0:
            clean = clean[:i]
            break
    return re.sub(r"^void\s+", "", clean.strip())


def has_spill(r: dict) -> bool:
    return (r["stack"] | r["local"] | r["stl"] | r["ldl"]) > 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Law 4 zero-spill gate (cuobjdump resource usage + SASS STL/LDL).")
    ap.add_argument("paths", nargs="+", help=".cu.o files, binaries, or build directories to scan")
    ap.add_argument("--strict-hot", action="store_true", help="Exit 1 if any hot kernel spills")
    ap.add_argument("--strict-all", action="store_true", help="Exit 1 if any kernel (including cold) spills")
    ap.add_argument("--include-tests", action="store_true", help="Include test_*.cu.o when scanning build directories")
    ap.add_argument("--arch", action="append", default=[], help="Filter to specific arch (e.g. sm_89); repeatable")
    ap.add_argument("--filter", default="", help="Substring filter on demangled kernel name or file")
    ap.add_argument("--all", action="store_true", help="Print all inspected kernels, not just spilling ones")
    ap.add_argument("--json", dest="json_path", default="", help="Write JSON report to path")
    ap.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump")
    ap.add_argument("--jobs", type=int, default=min(16, max(1, os.cpu_count() or 4)), help="Parallel workers")
    args = ap.parse_args(argv)

    cuobjdump, targets = find_tool("cuobjdump", args.cuobjdump), discover_targets(args.paths, args.include_tests)
    if not targets:
        print("check_spills: no CUDA objects or binaries found", file=sys.stderr)
        return 2

    base = Path(args.paths[0]).resolve() if len(args.paths) == 1 and Path(args.paths[0]).is_dir() else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        raw = [row for rows in ex.map(lambda t: inspect_file(cuobjdump, t, base), targets) for row in rows]

    demangled, arches_want, filt = demangle_batch([r[2] for r in raw]), set(args.arch), args.filter.lower()
    records: list[dict] = []
    for rel, arch, mangled, regs, smem, stack, local, stl, ldl in raw:
        if arches_want and arch not in arches_want:
            continue
        short = shorten_symbol(demangled.get(mangled, mangled))
        low = f"{short} {rel}".lower()
        if filt and filt not in low:
            continue
        allow = any(tok in low for tok in COLD_ALLOWLIST)
        records.append({
            "file": rel, "arch": arch, "mangled": mangled, "name": short,
            "regs": regs, "smem": smem, "stack": stack, "local": local, "stl": stl, "ldl": ldl,
            "hot": not allow, "allowlisted": allow,
        })

    records.sort(key=lambda r: (-(r["stack"] + r["local"]), -(r["stl"] + r["ldl"]), r["arch"], r["name"]))
    spilling = [r for r in records if has_spill(r)]
    hot_spills = [r for r in spilling if r["hot"]]
    arches = sorted({r["arch"] for r in records})

    print(f"## Law 4 Zero-Spill Audit (`cuobjdump`) — {len(targets)} target(s), {len(records)} kernel-arch entries ({', '.join(arches) or 'none'})\n")
    shown = records if args.all else spilling
    if shown:
        print("| Status | Arch | Kernel | File | REGS | SMEM (B) | STACK (B) | LOCAL (B) | STL | LDL |")
        print("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in shown:
            st = "PASS" if not has_spill(r) else ("FAIL(hot)" if r["hot"] else "ALLOWLIST(cold)")
            print(f"| {st} | `{r['arch']}` | `{r['name']}` | `{r['file']}` | {r['regs']} | {r['smem']} | **{r['stack']}** | **{r['local']}** | **{r['stl']}** | **{r['ldl']}** |")
        print("")
    else:
        print("All inspected kernels compiled with `STACK:0 LOCAL:0 0 STL/LDL`.\n")
    print(f"Summary: **{len(hot_spills)}** hot spill(s), **{len(spilling) - len(hot_spills)}** allowlisted cold spill(s), **{len(records)}** total kernel-arch entries checked.")

    if args.json_path:
        out_p = Path(args.json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({
            "targets": len(targets), "arches": arches, "total_entries": len(records),
            "hot_spill_count": len(hot_spills), "cold_spill_count": len(spilling) - len(hot_spills),
            "spills": spilling, "all": records if args.all else None,
        }, indent=2) + "\n", encoding="utf-8")

    return 1 if (args.strict_all and spilling) or (args.strict_hot and hot_spills) else 0


if __name__ == "__main__":
    sys.exit(main())
