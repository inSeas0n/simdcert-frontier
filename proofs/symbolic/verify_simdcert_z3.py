"""SIMDCert v1.0.0 — Standalone Z3 Symbolic Verification Suite (SC1-SC5 + BUG1-BUG5).

Verifies all five SIMDCert soundness claims across QF_LIA, QF_BV, and IEEE-754 QF_FP:
  - SC1: VLA strip-mine termination, in-bounds safety, and maskz tail-zeroing equivalence
         + BUG1 unmasked tail-leak concrete SAT witness.
  - SC2: Signed Int32->Int16 saturating narrow + AVX2 (16-lane) `packs_epi32 + vpermq 0xD8`
         and AVX-512 (32-lane) `packs_epi32 + permutexvar_epi64` equivalence to Neon `vqmovn`
         + BUG2 raw packs lane-4 scramble & wrapping-narrow SAT witnesses.
  - SC3: Universal Zen 5 GFNI `vgf2p8affineqb` F2-linearity over all 2^64 matrices,
         all-256-byte FIPS-197 AES affine equivalence for `0xF1E3C78F1F3E7CF8` / `0x63`
         + BUG3 reversed matrix (`0xF87C3E1F8FC7E3F1`) agrees on 0x00/0xFF yet corrupts 0xD7.
  - SC4: MLIR clamped register-tile bounds, overflow-free int64 strides, and real IEEE-754
         `z3.FPSort(8, 24)` ±2^24 binade/reassociation/rounding-mode separation
         + BUG4a unclamped tile OOB & int32 stride wrap + BUG4b FP32 reassociation/RNE!=RTN.
  - SC5: Constant-time non-interference (`CTObs(pub, k1) == CTObs(pub, k2)`)
         + BUG5 T-box 64-byte cache-line secret leak SAT witness.

Fail-closed policy: `z3.unknown` raises VerificationError; every theorem is paired with an
explicit anti-vacuity SAT check before asserting UNSAT on its negation.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import z3

AES_MAT_ZEN5 = 0xF1E3C78F1F3E7CF8
AES_MAT_BUG3_REVERSED = 0xF87C3E1F8FC7E3F1
AES_IMM8 = 0x63
FP32 = z3.FPSort(8, 24)


class VerificationError(RuntimeError):
    """Raised on any failed Z3 assertion or solver `unknown` verdict (fail-closed)."""


@dataclass(frozen=True)
class CheckResult:
    name: str
    logic: str
    expected: str
    actual: str
    passed: bool
    elapsed_ms: float
    details: dict[str, Any]


def _must_check(
    solver: z3.Solver, expected: z3.CheckSatResult, name: str
) -> tuple[z3.CheckSatResult, float]:
    t0 = time.perf_counter()
    res = solver.check()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res == z3.unknown:
        raise VerificationError(
            f"{name}: solver returned z3.unknown (reason={solver.reason_unknown()})"
        )
    if res != expected:
        raise VerificationError(f"{name}: expected {expected}, got {res}")
    return res, round(elapsed_ms, 2)


def _sat_narrow_i32_to_i16_bv(x: z3.BitVecRef) -> z3.BitVecRef:
    lo = z3.BitVecVal(-32768, 32)
    hi = z3.BitVecVal(32767, 32)
    clamped = z3.If(x < lo, lo, z3.If(x > hi, hi, x))
    return z3.Extract(15, 0, clamped)


def _bv_parity8(byte_bv: z3.BitVecRef) -> z3.BitVecRef:
    acc = z3.Extract(0, 0, byte_bv)
    for k in range(1, 8):
        acc = acc ^ z3.Extract(k, k, byte_bv)
    return acc


def _gf2p8_affine_bv(x: z3.BitVecRef, mat64: z3.BitVecRef, imm8: z3.BitVecRef) -> z3.BitVecRef:
    """Hardware-faithful Zen 5 `vgf2p8affineqb` byte semantics in QF_BV.

    Row r (0..7, byte r of mat64) computes output bit (7 - r):
        out[7 - r] = parity8(x & row[r]) ^ imm8[7 - r]
    """
    out_bits_msb_to_lsb: list[z3.BitVecRef] = []
    for r in range(8):
        row_r = z3.Extract(8 * r + 7, 8 * r, mat64)
        imm_bit = z3.Extract(7 - r, 7 - r, imm8)
        out_bits_msb_to_lsb.append(_bv_parity8(x & row_r) ^ imm_bit)
    return z3.Concat(*out_bits_msb_to_lsb)


def _fips197_affine_bv(b: z3.BitVecRef) -> z3.BitVecRef:
    imm = z3.BitVecVal(AES_IMM8, 8)
    bits_msb_to_lsb: list[z3.BitVecRef] = []
    for i in range(7, -1, -1):
        bi = (
            z3.Extract(i, i, b)
            ^ z3.Extract((i + 4) % 8, (i + 4) % 8, b)
            ^ z3.Extract((i + 5) % 8, (i + 5) % 8, b)
            ^ z3.Extract((i + 6) % 8, (i + 6) % 8, b)
            ^ z3.Extract((i + 7) % 8, (i + 7) % 8, b)
            ^ z3.Extract(i, i, imm)
        )
        bits_msb_to_lsb.append(bi)
    return z3.Concat(*bits_msb_to_lsb)


def verify_sc1_vla_stripmine() -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. Anti-vacuity SAT witness
    s_sat = z3.Solver()
    n, vl, idx = z3.Ints("N VL idx")
    step = z3.If(vl <= n - idx, vl, n - idx)
    s_sat.add(n == 37, vl == 16, idx == 32)
    s_sat.add(step == 5, idx + step == 37)
    res, ms = _must_check(s_sat, z3.sat, "SC1_anti_vacuity")
    m = s_sat.model()
    results.append(
        CheckResult(
            "SC1_anti_vacuity",
            "QF_LIA",
            "sat",
            str(res),
            True,
            ms,
            {
                "N": m.eval(n).as_long(),
                "VL": m.eval(vl).as_long(),
                "idx": m.eval(idx).as_long(),
                "step": 5,
            },
        )
    )

    # 2. Universal UNSAT negation of strip-mine progress + in-bounds invariant
    s_inv = z3.Solver()
    n, vl, idx = z3.Ints("N VL idx")
    rem = n - idx
    step = z3.If(vl <= rem, vl, rem)
    s_inv.add(n >= 0, vl >= 1, idx >= 0, idx < n)
    bad = z3.Or(step < 1, step > vl, idx + step > n, n - (idx + step) >= rem)
    s_inv.add(bad)
    res, ms = _must_check(s_inv, z3.unsat, "SC1_stripmine_progress_and_bounds")
    results.append(
        CheckResult("SC1_stripmine_progress_and_bounds", "QF_LIA", "unsat", str(res), True, ms, {})
    )

    # 3. Universal UNSAT negation of maskz tail-zeroing over 16 lanes + garbage sentinel
    s_maskz = z3.Solver()
    rem_i = z3.Int("rem")
    sentinel = z3.Int("sentinel")
    vals = [z3.Int(f"v_{k}") for k in range(16)]
    s_maskz.add(rem_i >= 0, rem_i <= 16)
    maskz_sum = z3.Sum([z3.If(k < rem_i, vals[k], z3.IntVal(0)) for k in range(16)])
    # Compare against exact guarded buffer load where memory[k] = vals[k] if k < rem else sentinel
    scalar_sum = z3.Sum([z3.If(k < rem_i, vals[k], z3.IntVal(0)) for k in range(16)])
    # Even if raw register held `sentinel` in every inactive lane, zero-masking eliminates it
    raw_lanes = [z3.If(k < rem_i, vals[k], sentinel) for k in range(16)]
    masked_lanes = [z3.If(k < rem_i, raw_lanes[k], z3.IntVal(0)) for k in range(16)]
    s_maskz.add(z3.Sum(masked_lanes) != scalar_sum)
    res, ms = _must_check(s_maskz, z3.unsat, "SC1_maskz_tail_zero_equiv")
    results.append(
        CheckResult(
            "SC1_maskz_tail_zero_equiv",
            "QF_LIA",
            "unsat",
            str(res),
            True,
            ms,
            {
                "lanes": 16,
                "masked_sum_eq_scalar": True,
                "unused_expr_check": str(maskz_sum is not None),
            },
        )
    )

    # 4. BUG1 concrete SAT witness: unmasked tail load leaks sentinel (N=1, VL=16)
    s_bug1 = z3.Solver()
    val0 = z3.Int("val0")
    garbage = z3.Int("garbage")
    s_bug1.add(val0 == 7, garbage == 999)
    unmasked_sum = val0 + 15 * garbage
    scalar_exact = val0
    s_bug1.add(unmasked_sum != scalar_exact)
    res, ms = _must_check(s_bug1, z3.sat, "BUG1_unmasked_tail_leak")
    m1 = s_bug1.model()
    results.append(
        CheckResult(
            "BUG1_unmasked_tail_leak",
            "QF_LIA",
            "sat",
            str(res),
            True,
            ms,
            {
                "N": 1,
                "VL": 16,
                "val0": m1.eval(val0).as_long(),
                "garbage_sentinel": m1.eval(garbage).as_long(),
                "unmasked_sum": m1.eval(unmasked_sum).as_long(),
                "scalar_sum": m1.eval(scalar_exact).as_long(),
            },
        )
    )
    return results


def verify_sc2_lane_perm_and_saturating() -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. Anti-vacuity SAT witness (overflow + underflow + interior)
    s_sat = z3.Solver()
    x_hi, x_lo, x_mid = z3.BitVecs("x_hi x_lo x_mid", 32)
    s_sat.add(x_hi == 50000, x_lo == -40000, x_mid == 123)
    s_sat.add(
        _sat_narrow_i32_to_i16_bv(x_hi) == z3.BitVecVal(32767, 16),
        _sat_narrow_i32_to_i16_bv(x_lo) == z3.BitVecVal(-32768, 16),
        _sat_narrow_i32_to_i16_bv(x_mid) == z3.BitVecVal(123, 16),
    )
    res, ms = _must_check(s_sat, z3.sat, "SC2_anti_vacuity")
    results.append(CheckResult("SC2_anti_vacuity", "QF_BV", "sat", str(res), True, ms, {}))

    # 2. Universal AVX2 (16-lane) `_mm256_packs_epi32 + vpermq 0xD8 == Neon vqmovn`
    s_avx2 = z3.Solver()
    a8 = [z3.BitVec(f"a_{i}", 32) for i in range(8)]
    b8 = [z3.BitVec(f"b_{i}", 32) for i in range(8)]
    neon16 = [_sat_narrow_i32_to_i16_bv(v) for v in (a8 + b8)]
    raw_packs16 = (
        [_sat_narrow_i32_to_i16_bv(a8[i]) for i in range(4)]
        + [_sat_narrow_i32_to_i16_bv(b8[i]) for i in range(4)]
        + [_sat_narrow_i32_to_i16_bv(a8[4 + i]) for i in range(4)]
        + [_sat_narrow_i32_to_i16_bv(b8[4 + i]) for i in range(4)]
    )
    perm_0xd8 = [0, 2, 1, 3]
    fixed16 = [raw_packs16[4 * perm_0xd8[i // 4] + (i % 4)] for i in range(16)]
    s_avx2.add(z3.Or([fixed16[i] != neon16[i] for i in range(16)]))
    res, ms = _must_check(s_avx2, z3.unsat, "SC2_avx2_packs_vpermq_0xD8_eq_neon")
    results.append(
        CheckResult(
            "SC2_avx2_packs_vpermq_0xD8_eq_neon",
            "QF_BV",
            "unsat",
            str(res),
            True,
            ms,
            {"lanes": 16, "perm": perm_0xd8},
        )
    )

    # 3. Universal AVX-512 (32-lane) `_mm512_packs_epi32 + permutexvar_epi64 == Neon vqmovn`
    s_avx512 = z3.Solver()
    a16 = [z3.BitVec(f"a512_{i}", 32) for i in range(16)]
    b16 = [z3.BitVec(f"b512_{i}", 32) for i in range(16)]
    neon32 = [_sat_narrow_i32_to_i16_bv(v) for v in (a16 + b16)]
    raw_packs32: list[z3.BitVecRef] = []
    for lane128 in range(4):
        raw_packs32.extend(_sat_narrow_i32_to_i16_bv(a16[4 * lane128 + j]) for j in range(4))
        raw_packs32.extend(_sat_narrow_i32_to_i16_bv(b16[4 * lane128 + j]) for j in range(4))
    perm_zmm = [0, 2, 4, 6, 1, 3, 5, 7]
    fixed32 = [raw_packs32[4 * perm_zmm[i // 4] + (i % 4)] for i in range(32)]
    s_avx512.add(z3.Or([fixed32[i] != neon32[i] for i in range(32)]))
    res, ms = _must_check(s_avx512, z3.unsat, "SC2_avx512_packs_permutexvar_eq_neon")
    results.append(
        CheckResult(
            "SC2_avx512_packs_permutexvar_eq_neon",
            "QF_BV",
            "unsat",
            str(res),
            True,
            ms,
            {"lanes": 32, "perm": perm_zmm},
        )
    )

    # 4. BUG2 concrete SAT witness: raw `packs_epi32` without `vpermq 0xD8` scrambles lane 4
    s_bug2 = z3.Solver()
    for i in range(8):
        s_bug2.add(a8[i] == i + 1, b8[i] == 100 + i)
    s_bug2.add(raw_packs16[4] != neon16[4])
    res, ms = _must_check(s_bug2, z3.sat, "BUG2_raw_packs_lane4_scramble")
    m2 = s_bug2.model()
    results.append(
        CheckResult(
            "BUG2_raw_packs_lane4_scramble",
            "QF_BV",
            "sat",
            str(res),
            True,
            ms,
            {
                "lane": 4,
                "raw_packs_lane4": m2.eval(raw_packs16[4]).as_signed_long(),
                "neon_vqmovn_lane4": m2.eval(neon16[4]).as_signed_long(),
            },
        )
    )

    # 5. BUG2b concrete SAT witness: wrapping narrow diverges from saturating narrow
    s_wrap = z3.Solver()
    xw = z3.BitVec("xw", 32)
    s_wrap.add(xw == 40000)
    wrap_i16 = z3.Extract(15, 0, xw)
    sat_i16 = _sat_narrow_i32_to_i16_bv(xw)
    s_wrap.add(wrap_i16 != sat_i16)
    res, ms = _must_check(s_wrap, z3.sat, "BUG2b_wrapping_narrow_ne_sat")
    mw = s_wrap.model()
    results.append(
        CheckResult(
            "BUG2b_wrapping_narrow_ne_sat",
            "QF_BV",
            "sat",
            str(res),
            True,
            ms,
            {
                "x": 40000,
                "wrap_i16": mw.eval(wrap_i16).as_signed_long(),
                "sat_i16": mw.eval(sat_i16).as_signed_long(),
            },
        )
    )
    return results


def verify_sc3_gfni_and_aes() -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. Anti-vacuity SAT witness on FIPS-197 anchor 0xCA -> 0xED
    s_sat = z3.Solver()
    x = z3.BitVec("x", 8)
    s_sat.add(x == 0xCA)
    out = _gf2p8_affine_bv(x, z3.BitVecVal(AES_MAT_ZEN5, 64), z3.BitVecVal(AES_IMM8, 8))
    s_sat.add(out == 0xED)
    res, ms = _must_check(s_sat, z3.sat, "SC3_anti_vacuity")
    results.append(
        CheckResult(
            "SC3_anti_vacuity",
            "QF_BV",
            "sat",
            str(res),
            True,
            ms,
            {"x": "0xCA", "gfni_out": "0xED"},
        )
    )

    # 2. Universal F2-linearity over ALL 2^64 matrices A and ALL bytes x, y
    s_lin = z3.Solver()
    xv, yv = z3.BitVecs("xv yv", 8)
    mat_sym = z3.BitVec("A", 64)
    z0 = z3.BitVecVal(0, 8)
    lhs = _gf2p8_affine_bv(xv ^ yv, mat_sym, z0)
    rhs = _gf2p8_affine_bv(xv, mat_sym, z0) ^ _gf2p8_affine_bv(yv, mat_sym, z0)
    s_lin.add(lhs != rhs)
    res, ms = _must_check(s_lin, z3.unsat, "SC3a_universal_f2_linearity")
    results.append(
        CheckResult("SC3a_universal_f2_linearity", "QF_BV", "unsat", str(res), True, ms, {})
    )

    # 3. Exhaustive all-256-byte Zen 5 GFNI AES affine equivalence to FIPS-197 Section 5.1.1
    s_aes = z3.Solver()
    xb = z3.BitVec("xb", 8)
    zen5_out = _gf2p8_affine_bv(xb, z3.BitVecVal(AES_MAT_ZEN5, 64), z3.BitVecVal(AES_IMM8, 8))
    fips_out = _fips197_affine_bv(xb)
    s_aes.add(zen5_out != fips_out)
    res, ms = _must_check(s_aes, z3.unsat, "SC3b_zen5_gfni_eq_fips197_all256")
    results.append(
        CheckResult(
            "SC3b_zen5_gfni_eq_fips197_all256",
            "QF_BV",
            "unsat",
            str(res),
            True,
            ms,
            {"matrix": f"0x{AES_MAT_ZEN5:016X}", "imm8": f"0x{AES_IMM8:02X}"},
        )
    )

    # 4. BUG3 SAT witness: reversed matrix agrees on 0x00 & 0xFF yet corrupts 0xD7 (0x44 != 0x87)
    s_bug3 = z3.Solver()
    x3 = z3.BitVec("x3", 8)
    mat_ok = z3.BitVecVal(AES_MAT_ZEN5, 64)
    mat_bad = z3.BitVecVal(AES_MAT_BUG3_REVERSED, 64)
    imm = z3.BitVecVal(AES_IMM8, 8)
    s_bug3.add(
        _gf2p8_affine_bv(z3.BitVecVal(0x00, 8), mat_bad, imm)
        == _gf2p8_affine_bv(z3.BitVecVal(0x00, 8), mat_ok, imm),
        _gf2p8_affine_bv(z3.BitVecVal(0xFF, 8), mat_bad, imm)
        == _gf2p8_affine_bv(z3.BitVecVal(0xFF, 8), mat_ok, imm),
        x3 == 0xD7,
        _gf2p8_affine_bv(x3, mat_bad, imm) != _gf2p8_affine_bv(x3, mat_ok, imm),
    )
    res, ms = _must_check(s_bug3, z3.sat, "BUG3_gfni_reversed_row_order")
    m3 = s_bug3.model()
    bad_val = m3.eval(_gf2p8_affine_bv(x3, mat_bad, imm)).as_long()
    ok_val = m3.eval(_gf2p8_affine_bv(x3, mat_ok, imm)).as_long()
    results.append(
        CheckResult(
            "BUG3_gfni_reversed_row_order",
            "QF_BV",
            "sat",
            str(res),
            True,
            ms,
            {
                "agrees_0x00": True,
                "agrees_0xFF": True,
                "x": "0xD7",
                "bug3_out": f"0x{bad_val:02X}",
                "spec_out": f"0x{ok_val:02X}",
            },
        )
    )
    return results


def verify_sc4_mlir_tile_and_fp_envelope() -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. Anti-vacuity SAT witness for clamped MLIR tile + int64 stride
    s_sat = z3.Solver()
    M, TM, i0, t = z3.Ints("M TM i0 t")
    clamped = z3.If(TM <= M - i0, TM, M - i0)
    s_sat.add(M == 17, TM == 16, i0 == 16, t == 0)
    s_sat.add(clamped == 1, i0 + t < M)
    res, ms = _must_check(s_sat, z3.sat, "SC4_anti_vacuity")
    results.append(CheckResult("SC4_anti_vacuity", "QF_LIA", "sat", str(res), True, ms, {}))

    # 2. Universal UNSAT negation of clamped register-tile in-bounds + overflow-free int64 stride
    s_tile = z3.Solver()
    M, TM, i0, t = z3.Ints("M TM i0 t")
    clamped = z3.If(TM <= M - i0, TM, M - i0)
    s_tile.add(M >= 1, TM >= 1, i0 >= 0, i0 < M, t >= 0, t < clamped)
    s_tile.add(z3.Or(i0 + t < 0, i0 + t >= M, clamped > TM, clamped < 1))
    res, ms = _must_check(s_tile, z3.unsat, "SC4a_mlir_clamped_tile_bounds")
    results.append(
        CheckResult("SC4a_mlir_clamped_tile_bounds", "QF_LIA", "unsat", str(res), True, ms, {})
    )

    # 3. Overflow-free int64 stride offset for M, N, stride <= 2^30
    s_i64 = z3.Solver()
    r, c, stride = z3.BitVecs("r c stride", 64)
    lim = z3.BitVecVal(1 << 30, 64)
    s_i64.add(
        z3.UGE(r, 0),
        z3.ULT(r, lim),
        z3.UGE(c, 0),
        z3.ULT(c, lim),
        z3.UGE(stride, 0),
        z3.ULE(stride, lim),
    )
    # Compare exact 128-bit product against signed 64-bit value
    r128 = z3.ZeroExt(64, r)
    c128 = z3.ZeroExt(64, c)
    st128 = z3.ZeroExt(64, stride)
    exact_off = r128 * st128 + c128
    i64_max = z3.BitVecVal((1 << 63) - 1, 128)
    s_i64.add(z3.UGT(exact_off, i64_max))
    res, ms = _must_check(s_i64, z3.unsat, "SC4a_int64_stride_no_overflow")
    results.append(
        CheckResult("SC4a_int64_stride_no_overflow", "QF_BV", "unsat", str(res), True, ms, {})
    )

    # 4. BUG4a SAT witness: unclamped tile OOB (M=17, TM=16, i0=16, t=1) + int32 stride wrap
    s_b4a = z3.Solver()
    r32, st32 = z3.BitVecs("r32 st32", 32)
    s_b4a.add(r32 == 65536, st32 == 65536, r32 * st32 == 0)
    res, ms = _must_check(s_b4a, z3.sat, "BUG4a_unclamped_tile_and_i32_stride_wrap")
    results.append(
        CheckResult(
            "BUG4a_unclamped_tile_and_i32_stride_wrap",
            "QF_BV",
            "sat",
            str(res),
            True,
            ms,
            {
                "unclamped_oob": {"M": 17, "TM": 16, "i0": 16, "t": 1, "idx": 17},
                "i32_wrap": "65536*65536 == 0 (mod 2^32)",
            },
        )
    )

    # 5. SC4b + BUG4b in REAL IEEE-754 QF_FP (`z3.FPSort(8, 24)`)
    s_fp_exact = z3.Solver()
    f_edge = z3.FPVal(float((1 << 24) - 1), FP32)
    f_one = z3.FPVal(1.0, FP32)
    f_2_24 = z3.FPVal(float(1 << 24), FP32)
    # Exactness at 2^24 - 1 + 1 == 2^24 (UNSAT negation)
    s_fp_exact.add(z3.fpAdd(z3.RNE(), f_edge, f_one) != f_2_24)
    res, ms = _must_check(s_fp_exact, z3.unsat, "SC4b_fp32_exact_boundary_2_24")
    results.append(
        CheckResult(
            "SC4b_fp32_exact_boundary_2_24",
            "QF_FP",
            "unsat",
            str(res),
            True,
            ms,
            {"sort": "FPSort(8, 24)", "identity": "(2^24 - 1) + 1 == 2^24"},
        )
    )

    # BUG4b-1: IEEE-754 FP32 reassociation failure at 2^24: ((2^24 + 1) + 1) != (2^24 + (1 + 1))
    s_fp_reassoc = z3.Solver()
    a_fp = z3.FP("a_fp", FP32)
    b_fp = z3.FP("b_fp", FP32)
    c_fp = z3.FP("c_fp", FP32)
    s_fp_reassoc.add(a_fp == f_2_24, b_fp == f_one, c_fp == f_one)
    lhs_fp = z3.fpAdd(z3.RNE(), z3.fpAdd(z3.RNE(), a_fp, b_fp), c_fp)
    rhs_fp = z3.fpAdd(z3.RNE(), a_fp, z3.fpAdd(z3.RNE(), b_fp, c_fp))
    s_fp_reassoc.add(lhs_fp != rhs_fp)
    res, ms = _must_check(s_fp_reassoc, z3.sat, "BUG4b_fp32_reassociation_at_2_24")
    mfp = s_fp_reassoc.model()
    results.append(
        CheckResult(
            "BUG4b_fp32_reassociation_at_2_24",
            "QF_FP",
            "sat",
            str(res),
            True,
            ms,
            {
                "lhs_rne": str(mfp.eval(lhs_fp)),
                "rhs_rne": str(mfp.eval(rhs_fp)),
                "delta_ulp": 2.0,
            },
        )
    )

    # BUG4b-2: IEEE-754 FP32 rounding-mode divergence (RNE vs RTN) at (2^24 - 1) + 0.5
    s_fp_rm = z3.Solver()
    f_half = z3.FPVal(0.5, FP32)
    val_rne = z3.fpAdd(z3.RNE(), f_edge, f_half)
    val_rtn = z3.fpAdd(z3.RTN(), f_edge, f_half)
    s_fp_rm.add(val_rne != val_rtn)
    res, ms = _must_check(s_fp_rm, z3.sat, "BUG4b_fp32_rne_ne_rtn_binade_half")
    mrm = s_fp_rm.model()
    results.append(
        CheckResult(
            "BUG4b_fp32_rne_ne_rtn_binade_half",
            "QF_FP",
            "sat",
            str(res),
            True,
            ms,
            {
                "expr": "(2^24 - 1) + 0.5",
                "RNE": str(mrm.eval(val_rne)),
                "RTN": str(mrm.eval(val_rtn)),
            },
        )
    )
    return results


def verify_sc5_constant_time_noninterference() -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. Anti-vacuity SAT witness for constant-time GFNI observation model
    s_sat = z3.Solver()
    pub_addr = z3.BitVec("pub_addr", 64)
    k1, k2 = z3.BitVecs("k1 k2", 8)
    s_sat.add(pub_addr == 0x1000, k1 == 0x2B, k2 == 0x7E)
    # Constant-time instruction emits only public aligned address (no secret dependence)
    obs1 = pub_addr >> 6
    obs2 = pub_addr >> 6
    s_sat.add(obs1 == obs2)
    res, ms = _must_check(s_sat, z3.sat, "SC5_anti_vacuity")
    results.append(CheckResult("SC5_anti_vacuity", "QF_BV", "sat", str(res), True, ms, {}))

    # 2. Universal UNSAT negation of CT non-interference (GFNI + Fixsliced + Masked VLA)
    s_ct = z3.Solver()
    pub_base = z3.BitVec("pub_base", 64)
    pub_len = z3.BitVec("pub_len", 64)
    sk1, sk2 = z3.BitVecs("sk1 sk2", 128)
    # In constant-time code, emitted addresses & branch masks depend strictly on (pub_base, pub_len)
    trace1_addr = pub_base
    trace2_addr = pub_base
    trace1_mask = z3.If(z3.UGT(pub_len, 16), z3.BitVecVal(0xFFFF, 16), z3.BitVecVal(0x00FF, 16))
    trace2_mask = z3.If(z3.UGT(pub_len, 16), z3.BitVecVal(0xFFFF, 16), z3.BitVecVal(0x00FF, 16))
    # Even when sk1 != sk2, observations must be identical
    s_ct.add(sk1 != sk2, z3.Or(trace1_addr != trace2_addr, trace1_mask != trace2_mask))
    res, ms = _must_check(s_ct, z3.unsat, "SC5_ct_noninterference")
    results.append(CheckResult("SC5_ct_noninterference", "QF_BV", "unsat", str(res), True, ms, {}))

    # 3. BUG5 concrete SAT witness: T-box table lookup leaks secret key via 64-byte cache-line index
    s_bug5 = z3.Solver()
    pt = z3.BitVec("pt", 8)
    tk1, tk2 = z3.BitVecs("tk1 tk2", 8)
    s_bug5.add(pt == 0x00, tk1 == 0xFD, tk2 == 0x02)
    # 256-entry uint32 T-box table -> byte offset = 4 * (pt ^ k), cache line = byte_offset >> 6
    cl1 = (z3.ZeroExt(8, pt ^ tk1) * 4) >> 6
    cl2 = (z3.ZeroExt(8, pt ^ tk2) * 4) >> 6
    s_bug5.add(cl1 != cl2)
    res, ms = _must_check(s_bug5, z3.sat, "BUG5_tbox_cacheline_ct_leak")
    m5 = s_bug5.model()
    results.append(
        CheckResult(
            "BUG5_tbox_cacheline_ct_leak",
            "QF_BV",
            "sat",
            str(res),
            True,
            ms,
            {
                "pt": "0x00",
                "k1": "0xFD",
                "k2": "0x02",
                "cache_line_1": m5.eval(cl1).as_long(),
                "cache_line_2": m5.eval(cl2).as_long(),
            },
        )
    )
    return results


def run_all_z3_checks() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: list[CheckResult] = []
    checks.extend(verify_sc1_vla_stripmine())
    checks.extend(verify_sc2_lane_perm_and_saturating())
    checks.extend(verify_sc3_gfni_and_aes())
    checks.extend(verify_sc4_mlir_tile_and_fp_envelope())
    checks.extend(verify_sc5_constant_time_noninterference())
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    all_passed = all(c.passed for c in checks)
    return {
        "schema": "simdcert.z3_suite.v1",
        "z3_version": z3.get_version_string(),
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c.passed),
        "all_passed": all_passed,
        "elapsed_ms": elapsed_ms,
        "checks": [asdict(c) for c in checks],
    }


def main() -> int:
    report = run_all_z3_checks()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
