"""Tests for the extra AArch64 NEON semantics in triton-fork's
``arch/arm/aarch64/extra`` module and the central dispatch hook.

Each case runs a concrete register-only instruction and checks the 128-bit
destination SIMD register value against an independently computed result.
"""
import sys

from triton import TritonContext, ARCH, Instruction

M128 = (1 << 128) - 1

CASES = [
    # (label, ea, encoding, inputs {reg: value}, dst reg, expected 128-bit value)
    ("dup v15.2s, w22", 0x100010150, "cf0e040e", {"w22": 0x11223344}, "v15",
     0x0000000000000000_1122334411223344),
    ("shl v22.4s, v21.4s, #1", 0x10002d7c0, "b656214f",
     {"v21": 0x00000004_00000003_00000002_00000001}, "v22",
     0x00000008_00000006_00000004_00000002),
    ("ushr v19.4s, v16.4s, #4", 0x10002dc8c, "13063c6f",
     {"v16": 0x80000010_00000020_00000030_00000040}, "v19",
     0x08000001_00000002_00000003_00000004),
    ("xtn2 v5.8h, v16.4s", 0x1000e7c0c, "052a614e",
     {"v5": 0x1111222233334444_5555666677778888,
      "v16": 0x00010002000300040005000600070008}, "v5",
     0x0002000400060008_5555666677778888),
    ("ushll v6.8h, v5.8b, #0", 0x1000e7c04, "a6a4082f",
     {"v5": 0x8877665544332211}, "v6",
     0x00880077006600550044003300220011),
    ("ushll2 v7.4s, v6.8h, #0", 0x1000e7c08, "c7a4106f",
     {"v6": 0x00080007000600050004000300020001}, "v7",
     0x00000008_00000007_00000006_00000005),
    ("ext v17.16b, v16.16b, v16.16b, #8", 0x100021800, "1142106e",
     {"v16": 0x0011223344556677_8899AABBCCDDEEFF}, "v17",
     0x8899AABBCCDDEEFF_0011223344556677),
    ("rev64 v2.2s, v2.2s", 0x1000f6a88, "4208a00e",
     {"v2": 0x11111111_22222222_33333333_44444444}, "v2",
     0x22222222_11111111_44444444_33333333),
    ("cmeq v22.4s, v23.4s, #0", 0x1000f5e6c, "f69aa04e",
     {"v23": 0x00000000_00000005_00000000_00000001}, "v22",
     0xFFFFFFFF_00000000_FFFFFFFF_00000000),
    ("mla v17.4s, v16.4s, v0.4s", 0x1000f2c80, "1196a04e",
     {"v17": 0x00000004_00000003_00000002_00000001,
      "v16": 0x00000028_0000001E_00000014_0000000A,
      "v0": 0x00000005_00000004_00000003_00000002}, "v17",
     0x000000CC_0000007B_0000003E_00000015),
    ("ushl v18.4s, v2.4s, v18.4s", 0x10002dc90, "5244b26e",
     {"v18": 0x00000004_FFFFFFFF_FFFFFFFE_00000001,
      "v2": 0x00000001_00000040_00000020_00000010}, "v18",
     0x00000010_00000020_00000008_00000020),
    ("mvni v13.2s, #1", 0x1000e7c00, "2d04002f", {}, "v13",
     0x0000000000000000_FFFFFFFEFFFFFFFE),
    ("bsl v22.16b, v6.16b, v7.16b", 0x1000f5e70, "d61c676e",
     {"v22": 0x00FF00FF00FF00FF00FF00FF00FF00FF,
      "v6": 0xAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA,
      "v7": 0x55555555555555555555555555555555}, "v22",
     0xAA55AA55AA55AA55AA55AA55AA55AA55),
    ("bit v11.16b, v14.16b, v12.16b", 0x100111c34, "cb1dac6e",
     {"v11": 0,
      "v14": 0xAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA,
      "v12": 0x00FF00FF00FF00FF00FF00FF00FF00FF}, "v11",
     0x00AA00AA00AA00AA00AA00AA00AA00AA),
    ("bif v16.16b, v17.16b, v18.16b", 0x1000294f4, "301ef26e",
     {"v16": 0,
      "v17": 0xAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA,
      "v18": 0x00FF00FF00FF00FF00FF00FF00FF00FF}, "v16",
     0xAA00AA00AA00AA00AA00AA00AA00AA00),
]


def main() -> int:
    failed = 0
    for label, ea, enc, inputs, dst, expected in CASES:
        ctx = TritonContext(ARCH.AARCH64)
        for reg, val in inputs.items():
            ctx.setConcreteRegisterValue(getattr(ctx.registers, reg), val)
        inst = Instruction(ea, bytes.fromhex(enc))
        rc = ctx.processing(inst)
        got = ctx.getConcreteRegisterValue(getattr(ctx.registers, dst)) & M128
        ok = (rc == 0) and (got == (expected & M128))
        if not ok:
            failed += 1
            print(f"FAIL {label}: rc={rc} disasm={inst} got={got:032x} expected={expected & M128:032x}")
        else:
            print(f"ok   {label}: {inst} -> {got:032x}")
    if failed:
        print(f"adid_extra: {failed} failure(s)")
        return 1
    print("adid_extra OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
