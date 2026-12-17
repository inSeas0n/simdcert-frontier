"""Hardware parity tests for the compiled Zen 5 AVX-512F + GFNI native DLL."""

from __future__ import annotations

import hashlib
import struct
import sys

from simdcert.mir_interp import (
    AES_MAT_ZEN5,
    avx2_packs_epi32,
    avx512_packs_epi32,
    fixsliced_aes128_encrypt_block,
    gf2p8_affine_byte,
    mlir_clamped_tile_gemm_f32,
    strip_mine_reduce_i32,
)
from simdcert.native_bridge import get_native_bridge
from simdcert.verify import verify_golden_4way


def test_4way_golden_parity_passes_100pct() -> None:
    report = verify_golden_4way()
    assert report.passed is True, f"Mismatches: {report.mismatches}"
    assert report.golden_sha256_matches_sidecar is True
    assert report.native_sha256_matches_hashlib is True
    assert report.checks_passed == report.checks_total
    assert report.checks_total >= 26


def test_cpuid_detects_avx512f_and_gfni() -> None:
    dll = get_native_bridge()
    feats = dll.feature_flags()
    if sys.platform == "win32":
        assert feats["avx512f"] is True
        assert feats["avx512bw"] is True
        assert feats["avx512vl"] is True
        assert feats["gfni"] is True
    else:
        for k in ("avx512f", "avx512bw", "avx512vl", "gfni"):
            assert isinstance(feats[k], bool)


def test_native_vla_stripmine_all_edge_lengths() -> None:
    dll = get_native_bridge()
    for n in (0, 1, 7, 15, 16, 17, 31, 37, 63, 64, 127, 257):
        data = [(i * 1000003 - 500000) % 2000000 - 1000000 for i in range(n)]
        assert dll.vla_stripmine_reduce_i32(data) == strip_mine_reduce_i32(data, vl_max=16)


def test_native_gfni_arbitrary_imm8_and_ecb_batch() -> None:
    dll = get_native_bridge()
    payload = bytes(range(256))
    # Verify Lean-proven imm8_split path on arbitrary non-AES imm8 values
    for imm8 in (0x00, 0x3A, 0x63, 0xA5, 0xFF):
        hw = dll.gfni_affine_batch(payload, AES_MAT_ZEN5, imm8)
        ref = bytes(gf2p8_affine_byte(b, AES_MAT_ZEN5, imm8) for b in payload)
        assert hw == ref

    # Verify 4-block-parallel ZMM ECB batch + 1-block tail (5 blocks total) against Fixsliced
    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    blocks = [
        bytes.fromhex("3243f6a8885a308d313198a2e0370734"),
        bytes.fromhex("00112233445566778899aabbccddeeff"),
        bytes([i for i in range(16)]),
        bytes([(i * 17 + 3) & 0xFF for i in range(16)]),
        bytes([(255 - i) for i in range(16)]),
    ]
    pt_buf = bytearray(b"".join(blocks))
    ct_buf = bytearray(len(pt_buf))
    dll.gfni_aes128_encrypt_ecb_into(pt_buf, key, ct_buf)
    for idx, blk in enumerate(blocks):
        got = bytes(ct_buf[16 * idx : 16 * (idx + 1)])
        exp = fixsliced_aes128_encrypt_block(blk, key)
        assert got == exp


def test_native_packs_and_mlir_clamped_gemm_bit_exact() -> None:
    dll = get_native_bridge()
    a8 = [-50000, -32768, -1, 0, 1, 32767, 50000, 1234]
    b8 = [10, 20, 30, 40, 50, 60, 70, 80]
    assert dll.sat_narrow_i32_i16_avx2(a8, b8, True) == avx2_packs_epi32(a8, b8, True)
    assert dll.sat_narrow_i32_i16_avx2(a8, b8, False) == avx2_packs_epi32(a8, b8, False)

    a16 = [i * 5000 - 38000 for i in range(16)]
    b16 = [38000 - i * 4500 for i in range(16)]
    assert dll.sat_narrow_i32_i16_avx512(a16, b16, True) == avx512_packs_epi32(a16, b16, True)

    # Bit-exact FP32 IEEE-754 non-FMA parity on non-multiple register-tile dimensions
    for m, n, k_dim in ((1, 1, 1), (5, 17, 9), (17, 33, 19), (31, 63, 11)):
        a = [float(((i * 7) % 13) - 6) * 0.25 for i in range(m * k_dim)]
        b = [float(((j * 5) % 11) - 5) * 0.5 for j in range(k_dim * n)]
        hw = dll.mlir_clamped_tile_gemm_f32(a, b, m, n, k_dim)
        ref = mlir_clamped_tile_gemm_f32(a, b, m, n, k_dim)
        assert struct.pack(f"<{len(hw)}f", *hw) == struct.pack(f"<{len(ref)}f", *ref)


def test_native_sha256_canonical_matches_hashlib() -> None:
    dll = get_native_bridge()
    for msg in (b"", b"abc", b"A" * 55, b"B" * 56, b"C" * 64, b"SIMDCert v1.0.0" * 17):
        assert dll.sha256_canonical(msg) == hashlib.sha256(msg).hexdigest()
