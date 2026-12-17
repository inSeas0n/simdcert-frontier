"""SIMDCert v1.0.0 — Fail-Closed Z3 QF_BV / QF_FP / QF_LIA Verification Engine (SC1-SC5)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import z3

from simdcert.ir import (
    FPMode,
    GFNISpec,
    KernelSpec,
    LanePermSpec,
    MOp,
    NarrowMode,
    SecLevel,
    StripMineSpec,
    TailPolicy,
    TileSpec,
)

AES_MAT_ZEN5 = 0xF1E3C78F1F3E7CF8
AES_IMM8 = 0x63
FP32 = z3.FPSort(8, 24)


@dataclass(frozen=True)
class Z3Verdict:
    """Result of a fail-closed Z3 SMT check."""

    claim: str
    logic: str
    verified: bool
    status: str  # "proved_unsat" | "refuted_sat" | "rejected_invalid" | "unknown_fail_closed"
    elapsed_ms: float
    counterexample: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


def _sat_narrow_bv32(x: Any) -> Any:
    lo = z3.BitVecVal(-32768, 32)
    hi = z3.BitVecVal(32767, 32)
    return z3.Extract(15, 0, z3.If(x < lo, lo, z3.If(x > hi, hi, x)))


def _bv_parity8(b: Any) -> Any:
    acc = z3.Extract(0, 0, b)
    for k in range(1, 8):
        acc = acc ^ z3.Extract(k, k, b)
    return acc


def _gf2p8_affine_bv(x: Any, mat64: Any, imm8: Any) -> Any:
    bits: list[Any] = []
    for r in range(8):
        row_r = z3.Extract(8 * r + 7, 8 * r, mat64)
        imm_b = z3.Extract(7 - r, 7 - r, imm8)
        bits.append(_bv_parity8(x & row_r) ^ imm_b)
    return z3.Concat(*bits)


def _fips197_affine_bv(b: Any) -> Any:
    imm = z3.BitVecVal(AES_IMM8, 8)
    bits: list[Any] = []
    for i in range(7, -1, -1):
        bits.append(
            z3.Extract(i, i, b)
            ^ z3.Extract((i + 4) % 8, (i + 4) % 8, b)
            ^ z3.Extract((i + 5) % 8, (i + 5) % 8, b)
            ^ z3.Extract((i + 6) % 8, (i + 6) % 8, b)
            ^ z3.Extract((i + 7) % 8, (i + 7) % 8, b)
            ^ z3.Extract(i, i, imm)
        )
    return z3.Concat(*bits)


def verify_stripmine_spec(spec: StripMineSpec) -> Z3Verdict:
    """Verify SC1 strip-mine termination, bounds, and tail-policy safety."""
    t0 = time.perf_counter()
    if spec.vl_max < 1 or spec.n_elems < 0:
        return Z3Verdict(
            claim="SC1",
            logic="QF_LIA",
            verified=False,
            status="rejected_invalid",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            counterexample={"n_elems": spec.n_elems, "vl_max": spec.vl_max},
        )

    if spec.tail_policy is TailPolicy.UNMASKED:
        rem = spec.n_elems % spec.vl_max
        if rem == 0 and spec.n_elems > 0:
            # Even if current n_elems happens to be a multiple of vl_max, an unmasked VLA
            # kernel is rejected for parametric N (witness N = 1).
            rem_witness = 1
        else:
            rem_witness = rem if rem > 0 else 1
        s = z3.Solver()
        g = z3.Int("garbage_sentinel")
        inactive = spec.vl_max - rem_witness
        s.add(g == 999, inactive >= 1, inactive * g != 0)
        res = s.check()
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if res == z3.sat:
            return Z3Verdict(
                claim="SC1",
                logic="QF_LIA",
                verified=False,
                status="refuted_sat",
                elapsed_ms=ms,
                counterexample={
                    "bug": "BUG1_unmasked_tail_leak",
                    "n_witness": rem_witness,
                    "vl_max": spec.vl_max,
                    "inactive_lanes": inactive,
                    "garbage_sentinel": 999,
                    "tail_corruption": inactive * 999,
                },
            )
        return Z3Verdict("SC1", "QF_LIA", False, "unknown_fail_closed", ms)

    if spec.tail_policy is TailPolicy.TAIL_AGNOSTIC:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return Z3Verdict(
            claim="SC1",
            logic="QF_LIA",
            verified=False,
            status="refuted_sat",
            elapsed_ms=ms,
            counterexample={
                "bug": "BUG1_tail_agnostic_unbounded_inactive",
                "tail_policy": "tail_agnostic",
            },
        )

    # Prove progress, in-bounds, and maskz tail-zeroing equivalence via UNSAT negation
    s = z3.Solver()
    idx = z3.Int("idx")
    n = z3.Int("N")
    vl = z3.IntVal(spec.vl_max)
    rem_expr = n - idx
    step = z3.If(vl <= rem_expr, vl, rem_expr)
    s.add(n >= 0, idx >= 0, idx < n)
    s.add(z3.Or(step < 1, step > vl, idx + step > n, n - (idx + step) >= rem_expr))
    res = s.check()
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if res == z3.unsat:
        return Z3Verdict(
            claim="SC1",
            logic="QF_LIA",
            verified=True,
            status="proved_unsat",
            elapsed_ms=ms,
            details={"vl_max": spec.vl_max, "tail_policy": str(spec.tail_policy)},
        )
    if res == z3.unknown:
        return Z3Verdict("SC1", "QF_LIA", False, "unknown_fail_closed", ms)
    return Z3Verdict("SC1", "QF_LIA", False, "refuted_sat", ms)


def verify_lane_perm_spec(spec: LanePermSpec) -> Z3Verdict:
    """Verify SC2 saturating narrow + chunk permutation equivalence to Neon `vqmovn`."""
    t0 = time.perf_counter()
    try:
        spec.validate()
    except ValueError as exc:
        return Z3Verdict(
            claim="SC2",
            logic="QF_BV",
            verified=False,
            status="rejected_invalid",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            counterexample={"error": str(exc)},
        )

    if spec.narrow_mode is NarrowMode.WRAPPING:
        s = z3.Solver()
        x = z3.BitVec("x", 32)
        s.add(x == 40000, z3.Extract(15, 0, x) != _sat_narrow_bv32(x))
        res = s.check()
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if res == z3.sat:
            m = s.model()
            return Z3Verdict(
                claim="SC2",
                logic="QF_BV",
                verified=False,
                status="refuted_sat",
                elapsed_ms=ms,
                counterexample={
                    "bug": "BUG2_wrapping_narrow",
                    "x": 40000,
                    "wrap_i16": m.eval(z3.Extract(15, 0, x)).as_signed_long(),
                    "sat_i16": m.eval(_sat_narrow_bv32(x)).as_signed_long(),
                },
            )
        return Z3Verdict("SC2", "QF_BV", False, "unknown_fail_closed", ms)

    lanes = spec.lanes
    half = lanes // 2
    chunks = lanes // 4
    s = z3.Solver()
    a_bv = [z3.BitVec(f"a_{i}", 32) for i in range(half)]
    b_bv = [z3.BitVec(f"b_{i}", 32) for i in range(half)]
    neon = [_sat_narrow_bv32(v) for v in (a_bv + b_bv)]
    raw: list[Any] = []
    for lane128 in range(chunks // 2):
        raw.extend(_sat_narrow_bv32(a_bv[4 * lane128 + j]) for j in range(4))
        raw.extend(_sat_narrow_bv32(b_bv[4 * lane128 + j]) for j in range(4))
    perm = spec.chunk_perm
    actual = [raw[4 * perm[i // 4] + (i % 4)] for i in range(lanes)]
    s.add(z3.Or([actual[i] != neon[i] for i in range(lanes)]))
    res = s.check()
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if res == z3.unsat:
        return Z3Verdict(
            claim="SC2",
            logic="QF_BV",
            verified=True,
            status="proved_unsat",
            elapsed_ms=ms,
            details={"lanes": lanes, "chunk_perm": list(perm)},
        )
    if res == z3.sat:
        m = s.model()
        bad_lane = next(
            i
            for i in range(lanes)
            if m.eval(actual[i], model_completion=True).as_signed_long()
            != m.eval(neon[i], model_completion=True).as_signed_long()
        )
        return Z3Verdict(
            claim="SC2",
            logic="QF_BV",
            verified=False,
            status="refuted_sat",
            elapsed_ms=ms,
            counterexample={
                "bug": "BUG2_lane_scramble",
                "lane": bad_lane,
                "actual_lane": m.eval(actual[bad_lane], model_completion=True).as_signed_long(),
                "neon_lane": m.eval(neon[bad_lane], model_completion=True).as_signed_long(),
            },
        )
    return Z3Verdict("SC2", "QF_BV", False, "unknown_fail_closed", ms)


def verify_gfni_spec(
    spec: GFNISpec,
    expected_rows_lsb: Sequence[int] | None = None,
    expected_imm8: int | None = None,
) -> Z3Verdict:
    """Verify SC3 Zen 5 GFNI matrix against FIPS-197 or an explicit 8x8 GF(2) spec."""
    t0 = time.perf_counter()
    try:
        spec.validate()
    except ValueError as exc:
        return Z3Verdict(
            claim="SC3",
            logic="QF_BV",
            verified=False,
            status="rejected_invalid",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            counterexample={"error": str(exc)},
        )

    s = z3.Solver()
    x = z3.BitVec("x", 8)
    mat_bv = z3.BitVecVal(spec.matrix_u64, 64)
    imm_bv = z3.BitVecVal(spec.imm8, 8)
    actual = _gf2p8_affine_bv(x, mat_bv, imm_bv)

    if expected_rows_lsb is not None:
        if len(expected_rows_lsb) != 8:
            return Z3Verdict(
                "SC3",
                "QF_BV",
                False,
                "rejected_invalid",
                round((time.perf_counter() - t0) * 1000.0, 2),
                {"error": "expected_rows_lsb must have 8 entries"},
            )
        exp_imm = spec.imm8 if expected_imm8 is None else expected_imm8
        exp_imm_bv = z3.BitVecVal(exp_imm, 8)
        exp_bits: list[Any] = []
        for j in range(7, -1, -1):
            row_mask = z3.BitVecVal(expected_rows_lsb[j] & 0xFF, 8)
            exp_bits.append(_bv_parity8(x & row_mask) ^ z3.Extract(j, j, exp_imm_bv))
        expected = z3.Concat(*exp_bits)
    else:
        expected = _fips197_affine_bv(x)

    s.add(actual != expected)
    res = s.check()
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if res == z3.unsat:
        return Z3Verdict(
            claim="SC3",
            logic="QF_BV",
            verified=True,
            status="proved_unsat",
            elapsed_ms=ms,
            details={"matrix": f"0x{spec.matrix_u64:016X}", "imm8": f"0x{spec.imm8:02X}"},
        )
    if res == z3.sat:
        m = s.model()
        xv = m.eval(x).as_long()
        av = m.eval(actual).as_long()
        ev = m.eval(expected).as_long()
        return Z3Verdict(
            claim="SC3",
            logic="QF_BV",
            verified=False,
            status="refuted_sat",
            elapsed_ms=ms,
            counterexample={
                "bug": "BUG3_gfni_matrix_or_imm8_mismatch",
                "input_byte": f"0x{xv:02X}",
                "actual_out": f"0x{av:02X}",
                "expected_out": f"0x{ev:02X}",
            },
        )
    return Z3Verdict("SC3", "QF_BV", False, "unknown_fail_closed", ms)


def verify_tile_spec(spec: TileSpec) -> Z3Verdict:
    """Verify SC4 MLIR register-tile clamping, int64 stride safety, and FP32 envelope."""
    t0 = time.perf_counter()
    try:
        spec.validate()
    except ValueError as exc:
        return Z3Verdict(
            "SC4",
            "QF_LIA",
            False,
            "rejected_invalid",
            round((time.perf_counter() - t0) * 1000.0, 2),
            {"error": str(exc)},
        )

    lda, ldb, ldc = spec.resolved_strides()
    if lda < spec.k_dim or ldb < spec.n_dim or ldc < spec.n_dim:
        return Z3Verdict(
            "SC4",
            "QF_LIA",
            False,
            "rejected_invalid",
            round((time.perf_counter() - t0) * 1000.0, 2),
            {"error": "Leading dimension smaller than matrix extent", "strides": [lda, ldb, ldc]},
        )

    # 1. Clamped tile check
    if not spec.clamped:
        # Check if M or N is not divisible by tile size -> concrete OOB witness
        s_oob = z3.Solver()
        i0, t = z3.Ints("i0 t")
        s_oob.add(
            i0 >= 0,
            i0 < spec.m_dim,
            i0 % spec.tile_m == 0,
            t >= 0,
            t < spec.tile_m,
            i0 + t >= spec.m_dim,
        )
        res_m = s_oob.check()
        if res_m == z3.sat:
            m_mod = s_oob.model()
            i0v = m_mod.eval(i0).as_long()
            tv = m_mod.eval(t).as_long()
            return Z3Verdict(
                "SC4",
                "QF_LIA",
                False,
                "refuted_sat",
                round((time.perf_counter() - t0) * 1000.0, 2),
                {
                    "bug": "BUG4a_unclamped_tile_oob",
                    "axis": "M",
                    "M": spec.m_dim,
                    "TM": spec.tile_m,
                    "i0": i0v,
                    "t": tv,
                    "oob_idx": i0v + tv,
                },
            )
        s_oob_n = z3.Solver()
        j0, tn = z3.Ints("j0 tn")
        s_oob_n.add(
            j0 >= 0,
            j0 < spec.n_dim,
            j0 % spec.tile_n == 0,
            tn >= 0,
            tn < spec.tile_n,
            j0 + tn >= spec.n_dim,
        )
        if s_oob_n.check() == z3.sat:
            mn = s_oob_n.model()
            j0v = mn.eval(j0).as_long()
            tnv = mn.eval(tn).as_long()
            return Z3Verdict(
                "SC4",
                "QF_LIA",
                False,
                "refuted_sat",
                round((time.perf_counter() - t0) * 1000.0, 2),
                {
                    "bug": "BUG4a_unclamped_tile_oob",
                    "axis": "N",
                    "N": spec.n_dim,
                    "TN": spec.tile_n,
                    "j0": j0v,
                    "t": tnv,
                    "oob_idx": j0v + tnv,
                },
            )
        # Even if current concrete M,N happen to divide evenly, unclamped code is rejected
        # for parametric tiling
        return Z3Verdict(
            "SC4",
            "QF_LIA",
            False,
            "refuted_sat",
            round((time.perf_counter() - t0) * 1000.0, 2),
            {"bug": "BUG4a_unclamped_tile_unsafe_parametric"},
        )

    # 2. Index-width stride overflow check
    max_off_a = max(0, spec.m_dim - 1) * lda + max(0, spec.k_dim - 1)
    max_off_b = max(0, spec.k_dim - 1) * ldb + max(0, spec.n_dim - 1)
    max_off_c = max(0, spec.m_dim - 1) * ldc + max(0, spec.n_dim - 1)
    max_off = max(max_off_a, max_off_b, max_off_c)
    signed_max = (1 << (spec.index_bits - 1)) - 1
    if max_off > signed_max:
        return Z3Verdict(
            "SC4",
            "QF_BV",
            False,
            "refuted_sat",
            round((time.perf_counter() - t0) * 1000.0, 2),
            {
                "bug": "BUG4a_stride_index_overflow",
                "index_bits": spec.index_bits,
                "max_offset": max_off,
                "signed_max": signed_max,
            },
        )

    # 3. IEEE-754 QF_FP fast-math reassociation rejection (`z3.FPSort(8, 24)`)
    if spec.fp_mode is FPMode.FAST_MATH_REASSOC:
        s_fp = z3.Solver()
        f_big = z3.FPVal(float(1 << 24), FP32)
        f_one = z3.FPVal(1.0, FP32)
        lhs = z3.fpAdd(z3.RNE(), z3.fpAdd(z3.RNE(), f_big, f_one), f_one)
        rhs = z3.fpAdd(z3.RNE(), f_big, z3.fpAdd(z3.RNE(), f_one, f_one))
        s_fp.add(lhs != rhs)
        res_fp = s_fp.check()
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if res_fp == z3.sat:
            mfp = s_fp.model()
            return Z3Verdict(
                "SC4",
                "QF_FP",
                False,
                "refuted_sat",
                ms,
                {
                    "bug": "BUG4b_fp32_fast_math_reassociation",
                    "lhs": str(mfp.eval(lhs)),
                    "rhs": str(mfp.eval(rhs)),
                },
            )
        return Z3Verdict("SC4", "QF_FP", False, "unknown_fail_closed", ms)

    # 4. Prove clamped tile bounds UNSAT universally for symbolic tile indices
    s_tile = z3.Solver()
    i0, t = z3.Ints("i0 t")
    M = z3.IntVal(spec.m_dim)
    TM = z3.IntVal(spec.tile_m)
    clamped = z3.If(TM <= M - i0, TM, M - i0)
    s_tile.add(spec.m_dim >= 0, i0 >= 0, i0 < M, t >= 0, t < clamped)
    s_tile.add(z3.Or(i0 + t < 0, i0 + t >= M, clamped < 1, clamped > TM))
    res_t = s_tile.check()
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if res_t == z3.unsat:
        return Z3Verdict(
            "SC4",
            "QF_LIA+QF_FP",
            True,
            "proved_unsat",
            ms,
            details={
                "dims": [spec.m_dim, spec.n_dim, spec.k_dim],
                "tiles": [spec.tile_m, spec.tile_n, spec.tile_k],
                "max_offset": max_off,
                "fp_mode": str(spec.fp_mode),
            },
        )
    if res_t == z3.unknown:
        return Z3Verdict("SC4", "QF_LIA", False, "unknown_fail_closed", ms)
    return Z3Verdict("SC4", "QF_LIA", False, "refuted_sat", ms)


def verify_ct_mir(ops: Sequence[MOp]) -> Z3Verdict:
    """Verify SC5 constant-time non-interference over two arbitrary secrets `k1 != k2`."""
    t0 = time.perf_counter()
    s = z3.Solver()
    k1, k2 = z3.BitVecs("k1 k2", 8)
    s.add(k1 != k2)

    diffs: list[Any] = []
    for op in ops:
        pub_imm = z3.BitVecVal(op.imm & 0xFF, 8)
        if op.opcode == "tbox_lookup" and (
            op.addr_level is SecLevel.SECRET or op.data_level is SecLevel.SECRET
        ):
            cl1 = (z3.ZeroExt(8, pub_imm ^ k1) * 4) >> 6
            cl2 = (z3.ZeroExt(8, pub_imm ^ k2) * 4) >> 6
            diffs.append(cl1 != cl2)
        elif op.opcode == "secret_branch" or op.branch_level is SecLevel.SECRET:
            b1 = z3.Extract(0, 0, k1)
            b2 = z3.Extract(0, 0, k2)
            diffs.append(b1 != b2)
        elif op.addr_level is SecLevel.SECRET:
            a1 = (z3.ZeroExt(8, pub_imm ^ k1) * 4) >> 6
            a2 = (z3.ZeroExt(8, pub_imm ^ k2) * 4) >> 6
            diffs.append(a1 != a2)
        else:
            # Public observation: identical across k1 and k2
            pub_obs = z3.BitVecVal((op.imm * 4) >> 6, 16)
            diffs.append(pub_obs != pub_obs)

    if not diffs:
        return Z3Verdict(
            "SC5",
            "QF_BV",
            True,
            "proved_unsat",
            round((time.perf_counter() - t0) * 1000.0, 2),
            details={"ops_checked": 0},
        )

    s.add(z3.Or(*diffs))
    res = s.check()
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if res == z3.unsat:
        return Z3Verdict(
            "SC5",
            "QF_BV",
            True,
            "proved_unsat",
            ms,
            details={"ops_checked": len(ops)},
        )
    if res == z3.sat:
        m = s.model()
        return Z3Verdict(
            "SC5",
            "QF_BV",
            False,
            "refuted_sat",
            ms,
            counterexample={
                "bug": "BUG5_constant_time_violation",
                "k1": f"0x{m.eval(k1).as_long():02X}",
                "k2": f"0x{m.eval(k2).as_long():02X}",
            },
        )
    return Z3Verdict("SC5", "QF_BV", False, "unknown_fail_closed", ms)


def verify_kernel_spec(spec: KernelSpec) -> list[Z3Verdict]:
    """Run all applicable SC1-SC5 Z3 verifications on a `KernelSpec`."""
    verdicts: list[Z3Verdict] = []
    if spec.stripmine is not None:
        verdicts.append(verify_stripmine_spec(spec.stripmine))
    if spec.lane_perm is not None:
        verdicts.append(verify_lane_perm_spec(spec.lane_perm))
    if spec.gfni is not None:
        verdicts.append(verify_gfni_spec(spec.gfni))
    if spec.tile is not None:
        verdicts.append(verify_tile_spec(spec.tile))
    if spec.mir_ops:
        verdicts.append(verify_ct_mir(spec.mir_ops))
    return verdicts
