"""SIMDCert v1.0.0 — Exact GF(2) Zen 5 GFNI Matrix Compiler & Z3 CEGIS Lane-Fixup Synthesizer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import z3

from simdcert.mir_interp import gf2p8_affine_byte


@dataclass(frozen=True)
class CompiledGFNIMatrix:
    """Verified Zen 5 `vgf2p8affineqb` matrix + imm8 compilation certificate."""

    matrix_u64: int
    imm8: int
    row_bytes_msb_first: tuple[int, ...]
    all_256_verified: bool
    is_invertible: bool
    inverse_matrix_u64: int | None
    inverse_imm8: int | None


@dataclass(frozen=True)
class SynthesizedLaneFixup:
    """Z3-synthesized minimal lane-fixup permutation matching Arm Neon `vqmovn`."""

    isa: str
    lanes: int
    chunk_perm: tuple[int, ...]
    vpermq_imm8: int | None
    verified_unsat: bool


def compile_gfni_matrix(
    rows_lsb_to_msb: Sequence[Sequence[int]] | Sequence[int],
    imm8: int = 0x00,
) -> CompiledGFNIMatrix:
    """Compile an 8x8 GF(2) linear map + constant `imm8` into Zen 5 `vgf2p8affineqb` uint64.

    Accepts either:
      - 8 rows (output bit `j = 0..7`, LSB-first) where each row is an 8-element `{0,1}` sequence
        (with index `k = 0..7` corresponding to input bit `k`), OR
      - 8 integers `row_masks[0..7]` where `row_masks[j]` is the 8-bit dot mask for output bit `j`.

    Packs output bit `j` into byte `(7 - j)` of the 64-bit immediate (Zen 5 hardware convention),
    exhaustively verifies all 256 bytes, and computes the exact GF(2) inverse if nonsingular.
    """
    if len(rows_lsb_to_msb) != 8:
        raise ValueError(f"Expected 8 rows for 8x8 GF(2) matrix, got {len(rows_lsb_to_msb)}")
    if not (0 <= imm8 < 256):
        raise ValueError(f"imm8 must be in 0..255, got {imm8}")

    row_masks_lsb: list[int] = []
    for row in rows_lsb_to_msb:
        if isinstance(row, int):
            if not (0 <= row < 256):
                raise ValueError(f"Row mask out of uint8 range: {row}")
            row_masks_lsb.append(row)
        else:
            if len(row) != 8:
                raise ValueError(f"Expected 8 columns per row, got {len(row)}")
            mask = 0
            for k, bit in enumerate(row):
                if bit not in (0, 1):
                    raise ValueError(f"Matrix entry must be 0 or 1, got {bit}")
                mask |= (int(bit) & 1) << k
            row_masks_lsb.append(mask)

    # Zen 5 MSB-row-first packing: byte r (0..7) computes output bit (7 - r)
    row_bytes_msb = tuple(row_masks_lsb[7 - r] for r in range(8))
    mat_u64 = 0
    for r, rb in enumerate(row_bytes_msb):
        mat_u64 |= (rb & 0xFF) << (8 * r)

    # Exhaustive all-256-byte mathematical check against matrix-vector product M*x ^ imm8
    all_ok = True
    for x in range(256):
        expected = 0
        for j in range(8):
            bit = ((x & row_masks_lsb[j]).bit_count() & 1) ^ ((imm8 >> j) & 1)
            expected |= bit << j
        if gf2p8_affine_byte(x, mat_u64, imm8) != expected:
            all_ok = False
            break

    # Compute exact GF(2) inverse via Gaussian elimination
    inv_rows = _invert_gf2_8x8(row_masks_lsb)
    if inv_rows is not None:
        inv_u64 = 0
        for r in range(8):
            inv_u64 |= (inv_rows[7 - r] & 0xFF) << (8 * r)
        # Inverse affine map of y = A x ^ c is x = A^{-1} y ^ (A^{-1} c)
        inv_imm = gf2p8_affine_byte(imm8, inv_u64, 0)
        is_inv = True
    else:
        inv_u64 = None
        inv_imm = None
        is_inv = False

    return CompiledGFNIMatrix(
        matrix_u64=mat_u64,
        imm8=imm8,
        row_bytes_msb_first=row_bytes_msb,
        all_256_verified=all_ok,
        is_invertible=is_inv,
        inverse_matrix_u64=inv_u64,
        inverse_imm8=inv_imm,
    )


def _invert_gf2_8x8(row_masks: Sequence[int]) -> list[int] | None:
    """Invert an 8x8 matrix over GF(2) represented by 8 row bitmasks (LSB=col 0)."""
    aug = [(row_masks[i] & 0xFF) | ((1 << i) << 8) for i in range(8)]
    for col in range(8):
        pivot = -1
        for r in range(col, 8):
            if (aug[r] >> col) & 1:
                pivot = r
                break
        if pivot < 0:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(8):
            if r != col and ((aug[r] >> col) & 1):
                aug[r] ^= aug[col]
    return [(aug[i] >> 8) & 0xFF for i in range(8)]


def compile_fips197_aes_gfni() -> CompiledGFNIMatrix:
    """Compile the FIPS-197 Section 5.1.1 AES affine matrix directly from its formula."""
    rows: list[list[int]] = []
    for i in range(8):
        row = [0] * 8
        for shift in (0, 4, 5, 6, 7):
            row[(i + shift) % 8] ^= 1
        rows.append(row)
    return compile_gfni_matrix(rows, imm8=0x63)


def _sat_narrow_bv(x: z3.BitVecRef) -> Any:
    lo = z3.BitVecVal(-32768, 32)
    hi = z3.BitVecVal(32767, 32)
    return z3.Extract(15, 0, z3.If(x < lo, lo, z3.If(x > hi, hi, x)))


def synthesize_lane_fixup(lanes: int = 16) -> SynthesizedLaneFixup:
    """Synthesize and Z3-certify the exact 64-bit chunk fixup permutation for `packs_epi32`.

    Uses CEGIS over Z3:
      1. Synthesizes `p[0..chunks-1]` matching Neon `vqmovn` on distinguishing lane tags.
      2. Universally verifies over symbolic 32-bit bitvectors (`UNSAT` negation) that
         `apply_perm(p, packs_epi32(a, b)) == neon_vqmovn(a, b)` across all `lanes` lanes.
    """
    if lanes not in (16, 32):
        raise ValueError(f"Expected lanes in {{16, 32}}, got {lanes}")
    chunks = lanes // 4
    half = lanes // 2

    # Build symbolic chunk map of raw packs_epi32:
    # For each 128-bit lane l (0..chunks/2-1):
    #   chunk 2*l   contains a[4*l .. 4*l+3]  (tag = l)
    #   chunk 2*l+1 contains b[4*l .. 4*l+3]  (tag = chunks//2 + l)
    raw_chunk_tags: list[int] = []
    for lane128 in range(chunks // 2):
        raw_chunk_tags.append(lane128)
        raw_chunk_tags.append((chunks // 2) + lane128)

    # Target Neon contiguous chunk tags are [0, 1, ..., chunks - 1]
    synth = z3.Solver()
    p_vars = [z3.Int(f"p_{c}") for c in range(chunks)]
    for c in range(chunks):
        synth.add(p_vars[c] >= 0, p_vars[c] < chunks)
        # Indexed lookup into raw_chunk_tags
        selected_tag = z3.IntVal(-1)
        for src in range(chunks):
            selected_tag = z3.If(p_vars[c] == src, z3.IntVal(raw_chunk_tags[src]), selected_tag)
        synth.add(selected_tag == c)
    synth.add(z3.Distinct(*p_vars))

    if synth.check() != z3.sat:
        raise RuntimeError(f"CEGIS synthesis failed for lanes={lanes}")
    model = synth.model()
    perm = tuple(model.eval(v).as_long() for v in p_vars)

    # Universal QF_BV verification on symbolic 32-bit bitvector inputs (fail-closed)
    ver = z3.Solver()
    a_bv = [z3.BitVec(f"a_{i}", 32) for i in range(half)]
    b_bv = [z3.BitVec(f"b_{i}", 32) for i in range(half)]
    neon_bv = [_sat_narrow_bv(v) for v in (a_bv + b_bv)]
    raw_bv: list[z3.BitVecRef] = []
    for lane128 in range(chunks // 2):
        raw_bv.extend(_sat_narrow_bv(a_bv[4 * lane128 + j]) for j in range(4))
        raw_bv.extend(_sat_narrow_bv(b_bv[4 * lane128 + j]) for j in range(4))
    fixed_bv = [raw_bv[4 * perm[i // 4] + (i % 4)] for i in range(lanes)]
    ver.add(z3.Or([fixed_bv[i] != neon_bv[i] for i in range(lanes)]))
    ver_res = ver.check()
    if ver_res != z3.unsat:
        raise RuntimeError(f"CEGIS universal verification failed (got {ver_res})")

    imm8 = None
    if lanes == 16:
        imm8 = perm[0] | (perm[1] << 2) | (perm[2] << 4) | (perm[3] << 6)
    return SynthesizedLaneFixup(
        isa="x86_avx2" if lanes == 16 else "x86_avx512",
        lanes=lanes,
        chunk_perm=perm,
        vpermq_imm8=imm8,
        verified_unsat=True,
    )
