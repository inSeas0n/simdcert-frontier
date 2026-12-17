"""Unit tests for ParamVecIR, MIR interpreter, Fixsliced AES-128, and MLIR FP32 GEMM."""

from __future__ import annotations

import struct

import pytest

from simdcert.ir import (
    GFNISpec,
    ISATarget,
    KernelSpec,
    LanePermSpec,
    MOp,
    SecLevel,
    StripMineSpec,
    TailPolicy,
    TileSpec,
)
from simdcert.mir_interp import (
    AES_IMM8,
    AES_MAT_BUG3_REVERSED,
    AES_MAT_ZEN5,
    avx2_packs_epi32,
    avx512_packs_epi32,
    eval_ct_mir,
    fips197_sbox_byte,
    fixsliced_aes128_encrypt_block,
    gf2p8_affine_byte,
    gf256_inv,
    gf256_mul,
    mlir_clamped_tile_gemm_f32,
    neon_vqmovn,
    sat_narrow_i32_to_i16,
    strip_mine_reduce_i32,
    vgf2p8_affineinv_byte,
    wrap_narrow_i32_to_i16,
)


def test_sec_level_lattice_laws() -> None:
    assert SecLevel.PUBLIC.lub(SecLevel.PUBLIC) is SecLevel.PUBLIC
    assert SecLevel.PUBLIC.lub(SecLevel.SECRET) is SecLevel.SECRET
    assert SecLevel.SECRET.lub(SecLevel.PUBLIC) is SecLevel.SECRET
    assert SecLevel.SECRET.lub(SecLevel.SECRET) is SecLevel.SECRET


def test_stripmine_maskz_vs_bug1_unmasked() -> None:
    for n in (0, 1, 7, 15, 16, 17, 31, 37, 63, 64, 127, 257):
        data = [(i * 19 - 53) for i in range(n)]
        expected = sum(data)
        for vl in (1, 4, 8, 16):
            assert strip_mine_reduce_i32(data, vl_max=vl, tail_policy=TailPolicy.MASKZ) == expected
    # BUG1 unmasked sentinel leak
    assert (
        strip_mine_reduce_i32([7], vl_max=16, tail_policy=TailPolicy.UNMASKED, garbage_sentinel=1)
        == 22
    )
    with pytest.raises(ValueError):
        strip_mine_reduce_i32([1, 2], vl_max=0)


def test_saturating_narrow_and_lane_perm_parity() -> None:
    assert sat_narrow_i32_to_i16(40000) == 32767
    assert sat_narrow_i32_to_i16(-40000) == -32768
    assert wrap_narrow_i32_to_i16(40000) == -25536

    a8 = [1, 2, 3, 4, 5, 6, 7, 8]
    b8 = [100, 101, 102, 103, 104, 105, 106, 107]
    assert avx2_packs_epi32(a8, b8, apply_vpermq_0xd8=True) == neon_vqmovn(a8, b8)
    assert avx2_packs_epi32(a8, b8, apply_vpermq_0xd8=False)[4] == 100
    assert neon_vqmovn(a8, b8)[4] == 5

    a16 = [-50000 + 7000 * i for i in range(16)]
    b16 = [50000 - 6500 * i for i in range(16)]
    assert avx512_packs_epi32(a16, b16, apply_permutexvar=True) == neon_vqmovn(a16, b16)
    assert avx512_packs_epi32(a16, b16, apply_permutexvar=False) != neon_vqmovn(a16, b16)


def test_gf256_inv_and_zen5_gfni_all_256_bytes() -> None:
    assert gf256_inv(0) == 0
    for x in range(1, 256):
        assert gf256_mul(x, gf256_inv(x)) == 1
    for x in range(256):
        assert vgf2p8_affineinv_byte(x, AES_MAT_ZEN5, AES_IMM8) == fips197_sbox_byte(x)
    # BUG3 witness: agrees on 0x00 and 0xFF, corrupts 0xD7
    assert gf2p8_affine_byte(0x00, AES_MAT_BUG3_REVERSED, AES_IMM8) == 0x63
    assert gf2p8_affine_byte(0xFF, AES_MAT_BUG3_REVERSED, AES_IMM8) == 0x9C
    assert gf2p8_affine_byte(0xD7, AES_MAT_ZEN5, AES_IMM8) == 0x87
    assert gf2p8_affine_byte(0xD7, AES_MAT_BUG3_REVERSED, AES_IMM8) == 0x44


def test_fixsliced_aes128_fips197_kats() -> None:
    # FIPS-197 Appendix B
    pt_b = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
    key_b = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    ct_b = fixsliced_aes128_encrypt_block(pt_b, key_b)
    assert ct_b.hex() == "3925841d02dc09fbdc118597196a0b32"

    # FIPS-197 Appendix C.1
    pt_c1 = bytes.fromhex("00112233445566778899aabbccddeeff")
    key_c1 = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
    ct_c1 = fixsliced_aes128_encrypt_block(pt_c1, key_c1)
    assert ct_c1.hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"


def test_mlir_clamped_gemm_exact_fp32() -> None:
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  # 2x3
    b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]  # 3x2
    c = mlir_clamped_tile_gemm_f32(a, b, m=2, n=2, k_dim=3)
    assert c == [58.0, 64.0, 139.0, 154.0]
    assert struct.pack("<4f", *c) == struct.pack("<4f", 58.0, 64.0, 139.0, 154.0)


def test_ct_mir_evaluator_and_kernel_digest() -> None:
    safe_ops = (
        MOp("vla_maskz_load", SecLevel.PUBLIC, SecLevel.PUBLIC, SecLevel.SECRET, imm=16),
        MOp("gfni_affineinv", SecLevel.PUBLIC, SecLevel.PUBLIC, SecLevel.SECRET, imm=0x63),
    )
    t1 = eval_ct_mir(safe_ops, secret_byte=0xFD)
    t2 = eval_ct_mir(safe_ops, secret_byte=0x02)
    assert not t1.leaked_secret and t1.events == t2.events

    leaky_ops = (MOp("tbox_lookup", SecLevel.SECRET, SecLevel.PUBLIC, SecLevel.SECRET, imm=0),)
    l1 = eval_ct_mir(leaky_ops, secret_byte=0xFD)
    l2 = eval_ct_mir(leaky_ops, secret_byte=0x02)
    assert l1.leaked_secret and l1.events != l2.events

    spec = KernelSpec(
        kernel_id="smoke_kernel",
        kind="stripmine",
        src_isa=ISATarget.RISCV_RVV,
        dst_isa=ISATarget.X86_AVX512_GFNI,
        stripmine=StripMineSpec(37, 16),
        lane_perm=LanePermSpec(ISATarget.ARM_NEON, ISATarget.X86_AVX2, 16),
        gfni=GFNISpec(AES_MAT_ZEN5, AES_IMM8, invert_in_gf256=True),
        tile=TileSpec(17, 33, 19, 4, 16),
        mir_ops=safe_ops,
    )
    assert len(spec.digest_sha256()) == 64
