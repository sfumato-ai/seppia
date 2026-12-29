#!/usr/bin/env python3
"""Unit tests for scripts/check_isa_isolation.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_isa_isolation as isa  # noqa: E402


class TestCheckIsaIsolation(unittest.TestCase):
    def test_classify_x86_insn_prefixes(self) -> None:
        self.assertEqual(isa.classify_x86_insn("55", "push %rbp"), "scalar")
        self.assertEqual(isa.classify_x86_insn("f3 0f 10 07", "movss (%rdi),%xmm0"), "scalar")
        self.assertEqual(isa.classify_x86_insn("c5 f8 77", "vzeroupper"), "vex")
        self.assertEqual(isa.classify_x86_insn("c4 e2 7d 50 c1", "{vex} vpdpbusd %ymm1,%ymm0,%ymm0"), "vex_vnni")
        self.assertEqual(isa.classify_x86_insn("62 f1 7f 48 7f 7c 24 04", "vmovdqu8 %zmm7,0x100(%rsp)"), "evex")
        self.assertEqual(isa.classify_x86_insn("62 f2 6e 48 52 e9", "vdpbf16ps %zmm1,%zmm2,%zmm5"), "bf16_vbmi")
        self.assertEqual(isa.classify_x86_insn("62 f2 7d 48 8d c1", "vpermb %zmm1,%zmm0,%zmm0"), "bf16_vbmi")
        self.assertEqual(isa.classify_x86_insn("c5 6d 34", ""), "cont")
        self.assertEqual(isa.classify_x86_insn("c4", ".byte 0xc4"), "scalar")
        self.assertEqual(isa.classify_x86_insn("62", ".byte 0x62"), "scalar")

    def test_nm_bans_weak_comdat_and_untagged_globals(self) -> None:
        clean_nm = "\n".join([
            "0000000000000000 t seppia::models::detail::quant::(anonymous namespace)::run_matvec_rows()",
            "0000000000000100 T seppia::models::detail::quant::matvec_avx512(QuantMatvecArgs const&, bool)",
            "0000000000000000 u seppia::models::detail::quant::k_e4m3_f32_lut",
        ])
        self.assertEqual(isa.check_nm_symbols(clean_nm, "quant_avx512.cpp.o", True, "avx512"), [])

        poisoned_nm = "\n".join([
            "0000000000000000 W void seppia::models::detail::quant::run_matvec_rows<8, int>()",
            "0000000000000200 T seppia::models::detail::quant::helper_without_tag()",
        ])
        errs = isa.check_nm_symbols(poisoned_nm, "quant_avx512.cpp.o", True, "avx512")
        self.assertEqual(len(errs), 2)
        self.assertIn("forbidden weak COMDAT", errs[0])
        self.assertIn("missing ISA tag 'avx512'", errs[1])

    def test_object_disasm_tier_ceilings(self) -> None:
        avx2_with_vnni = "\n".join([
            "0000000000000000 <dot_q4_0>:",
            "   0:\tc5 f8 57 c0             vxorps %xmm0,%xmm0,%xmm0",
            "   4:\tc4 e2 7d 50 c1          {vex} vpdpbusd %ymm1,%ymm0,%ymm0",
        ])
        self.assertEqual(len(isa.check_object_disasm(avx2_with_vnni, "quant_avx2.cpp.o", "avx2")), 1)
        self.assertEqual(isa.check_object_disasm(avx2_with_vnni, "avx2_vnni.cpp.o", "avx2_vnni"), [])

        vnni_with_evex = "\n".join([
            "0000000000000000 <dot_q4_0_vnni>:",
            "   0:\t62 f2 7d 28 50 c1       vpdpbusd %ymm1,%ymm0,%ymm0",
        ])
        errs = isa.check_object_disasm(vnni_with_evex, "avx2_vnni.cpp.o", "avx2_vnni")
        self.assertEqual(len(errs), 1)
        self.assertIn("forbidden evex", errs[0])

        avx512_bf16_isolated = "\n".join([
            "0000000000000000 <bf16_matvec_avx512_bf16_impl>:",
            "   0:\t62 f2 6e 48 52 e9       vdpbf16ps %zmm1,%zmm2,%zmm5",
            "0000000000000040 <matvec_avx512>:",
            "   40:\t62 f1 7f 48 7f 07       vmovdqu8 %zmm0,(%rdi)",
        ])
        self.assertEqual(isa.check_object_disasm(avx512_bf16_isolated, "quant_avx512.cpp.o", "avx512"), [])

        avx512_bf16_leak = "\n".join([
            "0000000000000040 <matvec_avx512>:",
            "   40:\t62 f2 6e 48 52 e9       vdpbf16ps %zmm1,%zmm2,%zmm5",
        ])
        errs = isa.check_object_disasm(avx512_bf16_leak, "quant_avx512.cpp.o", "avx512")
        self.assertEqual(len(errs), 1)
        self.assertIn("forbidden bf16_vbmi", errs[0])

        empty_errs = isa.check_object_disasm("", "stripped.cpp.o", "avx2")
        self.assertEqual(len(empty_errs), 1)
        self.assertIn("0 functions disassembled", empty_errs[0])

    def test_linked_disasm_catches_comdat_evex_leak_and_fnptr(self) -> None:
        poisoned_linked = "\n".join([
            "0000000000001000 <seppia::models::detail::quant::matvec_scalar(seppia::models::detail::quant::QuantMatvecArgs const&)>:",
            "  1000:\t48 8d 05 f9 0f 00 00    lea    0xff9(%rip),%rax        # 2000 <dot_q4_0_blk>",
            "  1007:\te8 f4 1f 00 00          call   3000 <void seppia::models::detail::quant::run_matvec_rows<8, int>()>",
            "0000000000002000 <dot_q4_0_blk>:",
            "  2000:\tf3 0f 58 c1             addss  %xmm1,%xmm0",
            "  2004:\tc3                      ret",
            "0000000000003000 <void seppia::models::detail::quant::run_matvec_rows<8, int>()>:",
            "  3000:\tc5 f9 ef c0             vpxor  %xmm0,%xmm0,%xmm0",
            "  3004:\t62 f1 7f 48 7f 7c 24 04 vmovdqu8 %zmm7,0x100(%rsp)",
            "  300c:\tc3                      ret",
            "0000000000004000 <seppia::models::detail::quant::matvec_avx2(seppia::models::detail::quant::QuantMatvecArgs const&)>:",
            "  4000:\tc5 f8 57 c0             vxorps %xmm0,%xmm0,%xmm0",
            "  4004:\tc3                      ret",
            "0000000000005000 <seppia::models::detail::quant::matvec_vnni(seppia::models::detail::quant::QuantMatvecArgs const&)>:",
            "  5000:\tc4 e2 7d 50 c1          {vex} vpdpbusd %ymm1,%ymm0,%ymm0",
            "  5005:\tc3                      ret",
            "0000000000006000 <seppia::models::detail::quant::matvec_avx512(seppia::models::detail::quant::QuantMatvecArgs const&, bool)>:",
            "  6000:\t62 f1 7f 48 7f 07       vmovdqu8 %zmm0,(%rdi)",
            "  6006:\tc3                      ret",
        ])
        errs, roots = isa.check_linked_disasm(poisoned_linked, "test_models_spill_all_quants")
        self.assertEqual(roots, 4)
        self.assertEqual(len(errs), 1)
        self.assertIn("forbidden evex", errs[0])
        self.assertIn("vmovdqu8", errs[0])

        clean_linked = "\n".join([
            "0000000000001000 <seppia::models::detail::quant::matvec_scalar(seppia::models::detail::quant::QuantMatvecArgs const&)>:",
            "  1000:\t48 8d 05 f9 0f 00 00    lea    0xff9(%rip),%rax        # 2000 <dot_q4_0_blk>",
            "  1007:\te8 f4 1f 00 00          call   3000 <scalar_run_matvec_rows>",
            "0000000000002000 <dot_q4_0_blk>:",
            "  2000:\tf3 0f 58 c1             addss  %xmm1,%xmm0",
            "  2004:\tc3                      ret",
            "0000000000003000 <scalar_run_matvec_rows>:",
            "  3000:\t0f 57 c0                xorps  %xmm0,%xmm0",
            "  3003:\tc3                      ret",
            "0000000000003800 <seppia::models::detail::quant::matvec_avx2(seppia::models::detail::quant::QuantMatvecArgs const&)>:",
            "  3800:\tc5 f8 57 c0             vxorps %xmm0,%xmm0,%xmm0",
            "  3804:\tc3                      ret",
            "0000000000003c00 <seppia::models::detail::quant::matvec_vnni(seppia::models::detail::quant::QuantMatvecArgs const&)>:",
            "  3c00:\tc4 e2 7d 50 c1          {vex} vpdpbusd %ymm1,%ymm0,%ymm0",
            "  3c05:\tc3                      ret",
            "0000000000004000 <seppia::models::detail::quant::matvec_avx512(seppia::models::detail::quant::QuantMatvecArgs const&, bool)>:",
            "  4000:\te8 fb 0f 00 00          call   5000 <bf16_matvec_avx512_bf16_impl>",
            "  4005:\t62 f1 7f 48 7f 07       vmovdqu8 %zmm0,(%rdi)",
            "  400b:\tc3                      ret",
            "0000000000005000 <bf16_matvec_avx512_bf16_impl>:",
            "  5000:\t62 f2 6e 48 52 e9       vdpbf16ps %zmm1,%zmm2,%zmm5",
            "  5006:\tc3                      ret",
        ])
        errs, roots = isa.check_linked_disasm(clean_linked, "test_models_spill_all_quants")
        self.assertEqual(roots, 4)
        self.assertEqual(errs, [])

        # Missing any single tier (e.g. only scalar present) must fail closed for each missing tier.
        scalar_only = "\n".join([
            "0000000000001000 <seppia::models::detail::quant::matvec_scalar(seppia::models::detail::quant::QuantMatvecArgs const&)>:",
            "  1000:\t0f 57 c0                xorps  %xmm0,%xmm0",
            "  1003:\tc3                      ret",
        ])
        missing_errs, missing_roots = isa.check_linked_disasm(scalar_only, "test_models_spill_all_quants")
        self.assertEqual(missing_roots, 1)
        self.assertEqual(len(missing_errs), 3)
        for tier in ("avx2", "avx2_vnni", "avx512"):
            self.assertTrue(any(f"[{tier}]" in e for e in missing_errs), missing_errs)

    def test_premerge_gate_gating_rules(self) -> None:
        import os
        import tempfile
        from unittest import mock
        import premerge_gate as gate

        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            obj_dir = bdir / isa.SPILL_OBJ_REL
            obj_dir.mkdir(parents=True)
            (obj_dir / "host.cpp.o").write_bytes(b"")

            with mock.patch.object(gate, "_run") as run_mock:
                with mock.patch.object(gate.sys, "platform", "win32"):
                    gate._maybe_check_isa_isolation(bdir)
                with mock.patch.object(gate.sys, "platform", "linux"), \
                     mock.patch.object(gate.platform, "machine", return_value="aarch64"):
                    gate._maybe_check_isa_isolation(bdir)
                self.assertEqual(run_mock.call_count, 0)

                env_local = {k: v for k, v in os.environ.items() if k != "CI"}
                with mock.patch.dict(os.environ, env_local, clear=True), \
                     mock.patch.object(gate.sys, "platform", "linux"), \
                     mock.patch.object(gate.platform, "machine", return_value="x86_64"):
                    with mock.patch.object(gate.shutil, "which", return_value=None):
                        gate._maybe_check_isa_isolation(bdir)
                    with mock.patch.object(gate.shutil, "which", return_value="/usr/bin/tool"):
                        gate._maybe_check_isa_isolation(bdir)
                self.assertEqual(run_mock.call_count, 0)

                with mock.patch.dict(os.environ, {"CI": "true"}, clear=False), \
                     mock.patch.object(gate.sys, "platform", "linux"), \
                     mock.patch.object(gate.platform, "machine", return_value="x86_64"), \
                     mock.patch.object(gate.shutil, "which", return_value=None):
                    gate._maybe_check_isa_isolation(bdir)
                self.assertEqual(run_mock.call_count, 1)


if __name__ == "__main__":
    unittest.main()
