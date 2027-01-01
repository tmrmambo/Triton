"""Smoke test for the Windows Triton wheel used by the adid deobfuscation work.

Checks that the Python binding loads, that AArch64 instruction processing
builds symbolic ASTs, and probes a few instruction forms present in adid.
"""
import sys

from triton import TritonContext, ARCH, MODE, Instruction


def main() -> int:
    ctx = TritonContext(ARCH.AARCH64)
    ctx.setMode(MODE.ALIGNED_MEMORY, True)

    # --- scalar symbolic ALU form: add x0, x1, x2  (0x8b020020)
    ctx.symbolizeRegister(ctx.registers.x1)
    ctx.symbolizeRegister(ctx.registers.x2)
    inst = Instruction(0x1000, bytes.fromhex("2000028b"))
    ok = ctx.processing(inst)
    if ok != 0:
        print("processing add failed:", ok)
        return 1
    ast = ctx.getRegisterAst(ctx.registers.x0)
    print("scalar add x0, x1, x2 AST:", ast)
    if not ast.isSymbolized():
        print("expected symbolic x0")
        return 1

    # --- bitwise mask form: and w9, w19, w8 (0x0a080269)
    ctx2 = TritonContext(ARCH.AARCH64)
    ctx2.setMode(MODE.ALIGNED_MEMORY, True)
    ctx2.symbolizeRegister(ctx2.registers.w19)
    ctx2.symbolizeRegister(ctx2.registers.w8)
    inst2 = Instruction(0x1000, bytes.fromhex("6902080a"))
    if ctx2.processing(inst2) != 0:
        print("processing and failed")
        return 1
    print("scalar and w9, w19, w8 AST:", ctx2.getRegisterAst(ctx2.registers.w9))

    # --- NEON probe (non-fatal for wheel smoke): eor v0.16b, v0.16b, v1.16b
    ctx3 = TritonContext(ARCH.AARCH64)
    ctx3.setMode(MODE.ALIGNED_MEMORY, True)
    try:
        inst3 = Instruction(0x1000, bytes.fromhex("001c216e"))
        rc = ctx3.processing(inst3)
        print("NEON eor v0.16b, v0.16b, v1.16b processing rc:", rc)
        if rc == 0:
            print("NEON eor AST:", ctx3.getRegisterAst(ctx3.registers.v0))
    except Exception as exc:
        print("NEON eor probe exception:", type(exc).__name__, exc)

    print("adid_smoke OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
