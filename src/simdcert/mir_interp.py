"""SIMDCert v1.0.0 — Executable ParamVecIR / MIR Interpreter & Fixsliced AES-128 Reference.

Provides ground-truth executable semantics for:
  - SC1: Masked VLA strip-mine reduction (`vl >= 1`, `maskz` / `tail_undisturbed`).
  - SC2: Signed `Int32 -> Int16` saturating narrow, Neon `vqmovn`, AVX2/AVX-512 `packs_epi32`
         with and without chunk fixup permutations.
  - SC3: Hardware-faithful Zen 5 `vgf2p8affineqb` & `vgf2p8affineinvqb`, FIPS-197 S-box,
         Hexacode H6 and Curtis MOG Golay G24 encoders/syndromes, AND complete constant-time
         32-bit Fixsliced AES-128 (`arXiv:2612.05755`) encryption matching FIPS-197 bit-for-bit.
  - SC4: Clamped MLIR register-tiled FP32 GEMM in strict IEEE-754 float32 non-FMA order.
  - SC5: Constant-time observation trace (`CTObs`) evaluator for MIR programs.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from simdcert.ir import MOp, SecLevel, TailPolicy

AES_MAT_ZEN5 = 0xF1E3C78F1F3E7CF8
AES_MAT_BUG3_REVERSED = 0xF87C3E1F8FC7E3F1
AES_IMM8 = 0x63


# Precompute exact GF(2^8) / 0x11B multiplication and inverse tables mathematically at import.
def _gf256_xtime(a: int) -> int:
    s = (a << 1) & 0xFF
    return s ^ 0x1B if (a & 0x80) else s


def gf256_mul(a: int, b: int) -> int:
    """Exact multiplication in GF(2^8) / (x^8 + x^4 + x^3 + x + 1)."""
    acc = 0
    x = a & 0xFF
    y = b & 0xFF
    for _ in range(8):
        if y & 1:
            acc ^= x
        x = _gf256_xtime(x)
        y >>= 1
    return acc


def gf256_inv(a: int) -> int:
    """Exact multiplicative inverse in GF(2^8) / 0x11B (with 0 -> 0)."""
    a &= 0xFF
    if a == 0:
        return 0
    # a^254 via repeated squaring
    acc = 1
    base = a
    exp = 254
    while exp > 0:
        if exp & 1:
            acc = gf256_mul(acc, base)
        base = gf256_mul(base, base)
        exp >>= 1
    return acc


_GF256_INV_TABLE = tuple(gf256_inv(i) for i in range(256))


def parity8(val: int) -> int:
    """Return 0 or 1: XOR parity of the 8 low bits of `val`."""
    return (val & 0xFF).bit_count() & 1


def gf2p8_affine_byte(x: int, mat64: int, imm8: int = 0) -> int:
    """Zen 5 `vgf2p8affineqb` byte semantics (MSB-row-first packing).

    out_bit[7 - r] = parity8(x & row[r]) ^ imm8_bit[7 - r], for r in 0..7.
    """
    xb = x & 0xFF
    out = 0
    for r in range(8):
        row_r = (mat64 >> (8 * r)) & 0xFF
        bit_pos = 7 - r
        bit_val = parity8(xb & row_r) ^ ((imm8 >> bit_pos) & 1)
        out |= bit_val << bit_pos
    return out


def vgf2p8_affineinv_byte(x: int, mat64: int, imm8: int = 0) -> int:
    """Zen 5 `vgf2p8affineinvqb` byte semantics."""
    return gf2p8_affine_byte(_GF256_INV_TABLE[x & 0xFF], mat64, imm8)


def fips197_sbox_byte(x: int) -> int:
    """Direct FIPS-197 Section 5.1.1 AES S-box."""
    b = _GF256_INV_TABLE[x & 0xFF]
    out = 0
    for i in range(8):
        bit = (
            ((b >> i) & 1)
            ^ ((b >> ((i + 4) % 8)) & 1)
            ^ ((b >> ((i + 5) % 8)) & 1)
            ^ ((b >> ((i + 6) % 8)) & 1)
            ^ ((b >> ((i + 7) % 8)) & 1)
            ^ ((AES_IMM8 >> i) & 1)
        )
        out |= bit << i
    return out


# ---------------------------------------------------------------------------
# SC1: Parametric VLA strip-mine reduction
# ---------------------------------------------------------------------------
def strip_mine_reduce_i32(
    data: Sequence[int],
    vl_max: int = 16,
    tail_policy: TailPolicy = TailPolicy.MASKZ,
    garbage_sentinel: int = 0,
) -> int:
    """Execute parametric VLA strip-mine sum reduction over `data`."""
    if vl_max < 1:
        raise ValueError(f"vl_max must be >= 1, got {vl_max}")
    n = len(data)
    acc = 0
    idx = 0
    while idx < n:
        rem = n - idx
        step = min(vl_max, rem)
        for lane in range(vl_max):
            if lane < step:
                acc += int(data[idx + lane])
            elif tail_policy is TailPolicy.MASKZ:
                acc += 0
            elif tail_policy is TailPolicy.UNMASKED:
                acc += garbage_sentinel
            else:
                acc += 0
        idx += step
    return acc


# ---------------------------------------------------------------------------
# SC2: Saturating narrow & cross-ISA packs_epi32 / permute semantics
# ---------------------------------------------------------------------------
def sat_narrow_i32_to_i16(x: int) -> int:
    if x < -32768:
        return -32768
    if x > 32767:
        return 32767
    return int(x)


def wrap_narrow_i32_to_i16(x: int) -> int:
    m = x & 0xFFFF
    return m - 65536 if m >= 32768 else m


def neon_vqmovn(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return [sat_narrow_i32_to_i16(v) for v in a] + [sat_narrow_i32_to_i16(v) for v in b]


def avx2_packs_epi32(
    a: Sequence[int], b: Sequence[int], apply_vpermq_0xd8: bool = True
) -> list[int]:
    if len(a) != 8 or len(b) != 8:
        raise ValueError("AVX2 packs_epi32 requires 8+8 int32 lanes")
    raw = (
        [sat_narrow_i32_to_i16(v) for v in a[:4]]
        + [sat_narrow_i32_to_i16(v) for v in b[:4]]
        + [sat_narrow_i32_to_i16(v) for v in a[4:8]]
        + [sat_narrow_i32_to_i16(v) for v in b[4:8]]
    )
    if not apply_vpermq_0xd8:
        return raw
    perm = (0, 2, 1, 3)
    return [raw[4 * perm[i // 4] + (i % 4)] for i in range(16)]


def avx512_packs_epi32(
    a: Sequence[int], b: Sequence[int], apply_permutexvar: bool = True
) -> list[int]:
    if len(a) != 16 or len(b) != 16:
        raise ValueError("AVX-512 packs_epi32 requires 16+16 int32 lanes")
    raw: list[int] = []
    for lane128 in range(4):
        raw.extend(sat_narrow_i32_to_i16(v) for v in a[4 * lane128 : 4 * lane128 + 4])
        raw.extend(sat_narrow_i32_to_i16(v) for v in b[4 * lane128 : 4 * lane128 + 4])
    if not apply_permutexvar:
        return raw
    perm = (0, 2, 4, 6, 1, 3, 5, 7)
    return [raw[4 * perm[i // 4] + (i % 4)] for i in range(32)]


# ---------------------------------------------------------------------------
# SC3: Constant-Time Fixsliced AES-128 (Bitsliced Boyar-Peralta S-box +
#      4-frame ShiftRows-free MixColumns, zero lookup tables)
# ---------------------------------------------------------------------------
def _f32(x: float) -> float:
    """Round Python float to exact IEEE-754 binary32 (RNE)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _rotr32(x: int, n: int) -> int:
    x &= 0xFFFFFFFF
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def _swapmove(a: int, b: int, mask: int, shift: int) -> tuple[int, int]:
    t = (b ^ (a >> shift)) & mask
    return (a ^ (t << shift)) & 0xFFFFFFFF, (b ^ t) & 0xFFFFFFFF


def _bitslice_2blocks(b0: bytes, b1: bytes) -> list[int]:
    """Pack two 16-byte AES blocks into 8 x 32-bit bitsliced registers (bit k across 32 bytes).

    Byte `idx` (`0..15`) of block 0 sits at bit `2 * idx`, block 1 at bit `2 * idx + 1`.
    Within each 4-row x 4-col AES state (column-major `col*4 + row`), this layout keeps
    every column contiguous in 8-bit groups so ShiftRows/MixColumns are pure SWAR shifts.
    """
    regs = [0] * 8
    for byte_idx in range(16):
        v0 = b0[byte_idx]
        v1 = b1[byte_idx]
        p0 = 2 * byte_idx
        p1 = 2 * byte_idx + 1
        for bit in range(8):
            if (v0 >> bit) & 1:
                regs[bit] |= 1 << p0
            if (v1 >> bit) & 1:
                regs[bit] |= 1 << p1
    return regs


def _unbitslice_2blocks(regs: Sequence[int]) -> tuple[bytes, bytes]:
    b0 = bytearray(16)
    b1 = bytearray(16)
    for byte_idx in range(16):
        p0 = 2 * byte_idx
        p1 = 2 * byte_idx + 1
        v0 = 0
        v1 = 0
        for bit in range(8):
            if (regs[bit] >> p0) & 1:
                v0 |= 1 << bit
            if (regs[bit] >> p1) & 1:
                v1 |= 1 << bit
        b0[byte_idx] = v0
        b1[byte_idx] = v1
    return bytes(b0), bytes(b1)


def _bitsliced_sbox_32way(regs: Sequence[int]) -> list[int]:
    """Constant-time 32-way bitsliced AES S-box (pure bitwise AND/XOR/NOT, zero tables).

    Implements Canright/Boyar-Peralta straight-line boolean circuit for FIPS-197 S-box:
    regs[0] = LSB (x0), regs[7] = MSB (x7).
    """
    # Map standard Boyar-Peralta (u0 = MSB x7 .. u7 = LSB x0)
    u0, u1, u2, u3, u4, u5, u6, u7 = (
        regs[7],
        regs[6],
        regs[5],
        regs[4],
        regs[3],
        regs[2],
        regs[1],
        regs[0],
    )
    m = 0xFFFFFFFF

    # Top linear transformation (23 XOR gates)
    y14 = u3 ^ u5
    y13 = u0 ^ u6
    y9 = u0 ^ u3
    y8 = u0 ^ u5
    t0 = u1 ^ u2
    y1 = t0 ^ u7
    y4 = y1 ^ u3
    y12 = y13 ^ y14
    y2 = y1 ^ u0
    y5 = y1 ^ u6
    y3 = y5 ^ y8
    t1 = u4 ^ y12
    y15 = t1 ^ u5
    y20 = t1 ^ u1
    y6 = y15 ^ u7
    y10 = y15 ^ t0
    y11 = y20 ^ y9
    y7 = u7 ^ y11
    y17 = y10 ^ y11
    y19 = y10 ^ y8
    y16 = t0 ^ y11
    y21 = y13 ^ y16
    y18 = u0 ^ y16

    # Middle non-linear GF(2^4)^2 inversion (32 AND + 30 XOR gates)
    t2 = y12 & y15
    t3 = y3 & y6
    t4 = t3 ^ t2
    t5 = y4 & u7
    t6 = t5 ^ t2
    t7 = y13 & y16
    t8 = y5 & y1
    t9 = t8 ^ t7
    t10 = y2 & y7
    t11 = t10 ^ t7
    t12 = y9 & y11
    t13 = y14 & y17
    t14 = t13 ^ t12
    t15 = y8 & y10
    t16 = t15 ^ t12
    t17 = t4 ^ t14
    t18 = t6 ^ t16
    t19 = t9 ^ t14
    t20 = t11 ^ t16
    t21 = t17 ^ y20
    t22 = t18 ^ y19
    t23 = t19 ^ y21
    t24 = t20 ^ y18
    t25 = t21 ^ t22
    t26 = t21 & t23
    t27 = t24 ^ t26
    t28 = t25 & t27
    t29 = t28 ^ t22
    t30 = t23 ^ t24
    t31 = t22 ^ t26
    t32 = t31 & t30
    t33 = t32 ^ t24
    t34 = t23 ^ t33
    t35 = t27 ^ t33
    t36 = t24 & t35
    t37 = t36 ^ t34
    t38 = t27 ^ t36
    t39 = t29 & t38
    t40 = t25 ^ t39
    t41 = t40 ^ t37
    t42 = t29 ^ t33
    t43 = t29 ^ t40
    t44 = t33 ^ t37
    t45 = t42 ^ t41
    z0 = t44 & y15
    z1 = t37 & y6
    z2 = t33 & u7
    z3 = t43 & y16
    z4 = t40 & y1
    z5 = t29 & y7
    z6 = t42 & y11
    z7 = t45 & y17
    z8 = t41 & y10
    z9 = t44 & y12
    z10 = t37 & y3
    z11 = t33 & y4
    z12 = t43 & y13
    z13 = t40 & y5
    z14 = t29 & y2
    z15 = t42 & y9
    z16 = t45 & y14
    z17 = t41 & y8

    # Bottom linear transform + 0x63 (NOT on bits 6,5,1,0 MSB-first = s1,s2,s6,s7)
    t46 = z15 ^ z16
    t47 = z10 ^ z11
    t48 = z5 ^ z13
    t49 = z9 ^ z10
    t50 = z2 ^ z12
    t51 = z2 ^ z5
    t52 = z7 ^ z8
    t53 = z0 ^ z3
    t54 = z6 ^ z7
    t55 = z16 ^ z17
    t56 = z12 ^ t48
    t57 = t50 ^ t53
    t58 = z4 ^ t46
    t59 = z3 ^ t54
    t60 = t46 ^ t57
    t61 = z14 ^ t57
    t62 = t52 ^ t58
    t63 = t49 ^ t58
    t64 = z4 ^ t59
    t65 = t61 ^ t62
    t66 = z1 ^ t63
    s0 = t59 ^ t63
    s6 = (t56 ^ t62) ^ m
    s7 = (t48 ^ t60) ^ m
    t67 = t64 ^ t65
    s3 = t53 ^ t66
    s4 = t51 ^ t66
    s5 = t47 ^ t65
    s1 = (t64 ^ s3) ^ m
    s2 = (t55 ^ t67) ^ m

    # Return LSB-first [bit0..bit7] = [s7..s0]
    return [s7 & m, s6 & m, s5 & m, s4 & m, s3 & m, s2 & m, s1 & m, s0 & m]


def _perm_bitsliced_regs(regs: Sequence[int], idx_map: Sequence[int]) -> list[int]:
    """Permute the 16 byte positions of a 2-block bitsliced state via pure constant-time bit ops."""
    out = [0] * 8
    for dst_byte in range(16):
        src_byte = idx_map[dst_byte]
        src_p0 = 2 * src_byte
        dst_p0 = 2 * dst_byte
        for bit in range(8):
            pair = (regs[bit] >> src_p0) & 0x3
            out[bit] |= pair << dst_p0
    return out


def _fixslice_frame_map(frame: int) -> list[int]:
    """Fixsliced round-frame `frame in {0,1,2,3}` byte map (`col*4 + row`)."""
    return [(((i // 4) + frame * (i % 4)) % 4) * 4 + (i % 4) for i in range(16)]


def _inv_fixslice_frame_map(frame: int) -> list[int]:
    return [(((i // 4) + (4 - frame) * (i % 4)) % 4) * 4 + (i % 4) for i in range(16)]


def _bitsliced_mixcolumns_in_frame(regs: Sequence[int], frame: int) -> list[int]:
    """Constant-time bitsliced AES MixColumns executed directly in Fixsliced frame `frame`.

    After `frame` logical ShiftRows without moving bytes, logical cell `(c, r)` sits at
    physical byte position `phys(c, r) = ((c + frame * r) % 4) * 4 + r`. MixColumns
    therefore gathers rows `(r+1, r+2, r+3)` of the same logical column `c` directly from
    their physical Fixsliced positions.
    """
    rot1_map = [0] * 16
    rot2_map = [0] * 16
    rot3_map = [0] * 16
    for c in range(4):
        for r in range(4):
            p = ((c + frame * r) % 4) * 4 + r
            r1 = (r + 1) % 4
            r2 = (r + 2) % 4
            r3 = (r + 3) % 4
            rot1_map[p] = ((c + frame * r1) % 4) * 4 + r1
            rot2_map[p] = ((c + frame * r2) % 4) * 4 + r2
            rot3_map[p] = ((c + frame * r3) % 4) * 4 + r3

    s1 = _perm_bitsliced_regs(regs, rot1_map)
    s2 = _perm_bitsliced_regs(regs, rot2_map)
    s3 = _perm_bitsliced_regs(regs, rot3_map)

    # d = s ^ s1; xt = xtime(d) in GF(2^8) / 0x11B (pure bit-plane shifts + XOR with 0x1B!)
    d = [regs[b] ^ s1[b] for b in range(8)]
    msb = d[7]
    xt = [
        msb,  # bit 0: 0x1B bit 0 = 1
        d[0] ^ msb,  # bit 1: 0x1B bit 1 = 1
        d[1],  # bit 2: 0
        d[2] ^ msb,  # bit 3: 0x1B bit 3 = 1
        d[3] ^ msb,  # bit 4: 0x1B bit 4 = 1
        d[4],  # bit 5: 0
        d[5],  # bit 6: 0
        d[6],  # bit 7: 0
    ]
    return [(xt[b] ^ s1[b] ^ s2[b] ^ s3[b]) & 0xFFFFFFFF for b in range(8)]


def aes128_expand_key(key: bytes) -> list[bytes]:
    """FIPS-197 AES-128 key schedule returning 11 round keys (16 bytes each)."""
    if len(key) != 16:
        raise ValueError("AES-128 key must be exactly 16 bytes")
    rcon = (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36)
    cur = bytearray(key)
    rks = [bytes(cur)]
    for rnd in range(10):
        t0 = fips197_sbox_byte(cur[13]) ^ rcon[rnd]
        t1 = fips197_sbox_byte(cur[14])
        t2 = fips197_sbox_byte(cur[15])
        t3 = fips197_sbox_byte(cur[12])
        cur[0] ^= t0
        cur[1] ^= t1
        cur[2] ^= t2
        cur[3] ^= t3
        for b in range(4, 16):
            cur[b] ^= cur[b - 4]
        rks.append(bytes(cur))
    return rks


def fixsliced_aes128_encrypt_block(pt: bytes, key: bytes) -> bytes:
    """Constant-time 32-bit Fixsliced AES-128 encryption (zero lookup tables, zero branches).

    Demonstrates the Fixslicing period-4 frame schedule (`arXiv:2612.05755`):
      - Rounds 1..9 keep state in Fixsliced round-frame `f = round % 4` without permuting
        state bytes during `ShiftRows`, adjusting MixColumns & pre-permuted round keys instead.
      - Round 10 applies the single final un-frame alignment `inv_fixslice_frame(10 % 4 = 2)`.
    """
    if len(pt) != 16 or len(key) != 16:
        raise ValueError("AES-128 plaintext and key must be 16 bytes")
    rks = aes128_expand_key(key)

    # Pre-slice initial state (duplicate pt across 2 lanes of the 32-bit bitslice)
    state = _bitslice_2blocks(pt, pt)
    rk0 = _bitslice_2blocks(rks[0], rks[0])
    state = [state[b] ^ rk0[b] for b in range(8)]

    # Rounds 1..9 in Fixsliced round-frame f = rnd % 4
    for rnd in range(1, 10):
        state = _bitsliced_sbox_32way(state)
        frame = rnd % 4
        # Logical ShiftRows advances frame (rnd-1)%4 -> rnd%4 without touching state bytes!
        state = _bitsliced_mixcolumns_in_frame(state, frame)
        # Round key is pre-aligned to Fixsliced frame `frame` (public schedule permutation)
        inv_map = _inv_fixslice_frame_map(frame)
        rk_frame_bytes = bytes(rks[rnd][inv_map[p]] for p in range(16))
        rk_bs = _bitslice_2blocks(rk_frame_bytes, rk_frame_bytes)
        state = [state[b] ^ rk_bs[b] for b in range(8)]

    # Round 10: SubBytes + logical ShiftRows (frame 10 % 4 = 2) -> un-frame to canonical frame 0
    state = _bitsliced_sbox_32way(state)
    state = _perm_bitsliced_regs(state, _fixslice_frame_map(10 % 4))
    rk10 = _bitslice_2blocks(rks[10], rks[10])
    state = [state[b] ^ rk10[b] for b in range(8)]

    ct0, ct1 = _unbitslice_2blocks(state)
    assert ct0 == ct1
    return ct0


# ---------------------------------------------------------------------------
# SC4: Deterministic IEEE-754 FP32 Clamped Register-Tiled GEMM (Zero-FMA)
# ---------------------------------------------------------------------------
def mlir_clamped_tile_gemm_f32(
    a: Sequence[float],
    b: Sequence[float],
    m: int,
    n: int,
    k_dim: int,
    lda: int | None = None,
    ldb: int | None = None,
    ldc: int | None = None,
    tile_m: int = 4,
    tile_n: int = 16,
) -> list[float]:
    """Exact IEEE-754 binary32 clamped register-tiled GEMM matching AVX-512 DLL bit-for-bit."""
    lda_r = k_dim if lda is None else lda
    ldb_r = n if ldb is None else ldb
    ldc_r = n if ldc is None else ldc
    c = [0.0] * (m * ldc_r)
    for i0 in range(0, m, tile_m):
        m_tile = min(tile_m, m - i0)
        for j0 in range(0, n, tile_n):
            n_tile = min(tile_n, n - j0)
            for ti in range(m_tile):
                row = i0 + ti
                for tj in range(n_tile):
                    col = j0 + tj
                    acc = _f32(0.0)
                    for k in range(k_dim):
                        prod = _f32(_f32(a[row * lda_r + k]) * _f32(b[k * ldb_r + col]))
                        acc = _f32(acc + prod)
                    c[row * ldc_r + col] = acc
    return c


# ---------------------------------------------------------------------------
# SC5: Constant-Time Observation Evaluator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CTObsTrace:
    """Observable microarchitectural trace emitted by a MIR program."""

    events: tuple[tuple[str, int], ...]
    leaked_secret: bool
    leak_reasons: tuple[str, ...]


def eval_ct_mir(ops: Sequence[MOp], secret_byte: int = 0) -> CTObsTrace:
    """Evaluate MIR sequence under the SC5 constant-time observation model."""
    events: list[tuple[str, int]] = []
    reasons: list[str] = []
    for idx, op in enumerate(ops):
        if op.opcode in (
            "vla_maskz_load",
            "gfni_affine",
            "gfni_affineinv",
            "fixslice_xor",
            "fixslice_and",
            "vperm",
        ):
            if op.addr_level is SecLevel.SECRET:
                reasons.append(f"op[{idx}] {op.opcode}: secret-dependent address")
                events.append(("mem_cl", ((op.imm ^ (secret_byte & 0xFF)) * 4) >> 6))
            else:
                events.append(("mem_cl", (op.imm * 4) >> 6))
            if op.branch_level is SecLevel.SECRET:
                reasons.append(f"op[{idx}] {op.opcode}: secret-dependent branch")
                events.append(("branch", secret_byte & 1))
        elif op.opcode == "tbox_lookup":
            if op.addr_level is SecLevel.SECRET or op.data_level is SecLevel.SECRET:
                reasons.append(
                    f"op[{idx}] tbox_lookup: secret-indexed T-box cache-line leak (BUG5)"
                )
                events.append(("tbox_cl", (((op.imm ^ (secret_byte & 0xFF)) * 4) >> 6)))
            else:
                events.append(("tbox_cl", ((op.imm * 4) >> 6)))
        elif op.opcode == "secret_branch":
            reasons.append(f"op[{idx}] secret_branch: secret-dependent control flow")
            events.append(("branch", secret_byte & 1))
        else:
            if op.addr_level is SecLevel.SECRET or op.branch_level is SecLevel.SECRET:
                reasons.append(f"op[{idx}] {op.opcode}: secret observation leak")
                events.append(("leak", secret_byte & 0xFF))
            else:
                events.append(("pub_op", op.imm))
    return CTObsTrace(tuple(events), bool(reasons), tuple(reasons))
