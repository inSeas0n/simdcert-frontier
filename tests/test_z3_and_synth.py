"""Unit tests for Z3 SC1-SC5 verification suite, GFNI compiler, and CEGIS lane synthesizer."""

from __future__ import annotations

from proofs.symbolic.verify_simdcert_z3 import run_all_z3_checks

from simdcert.ir import (
    FPMode,
    GFNISpec,
    ISATarget,
    LanePermSpec,
    MOp,
    NarrowMode,
    SecLevel,
    StripMineSpec,
    TailPolicy,
    TileSpec,
)
from simdcert.mir_interp import AES_IMM8, AES_MAT_BUG3_REVERSED, AES_MAT_ZEN5, gf2p8_affine_byte
from simdcert.synthesizer import (
    compile_fips197_aes_gfni,
    compile_gfni_matrix,
    synthesize_lane_fixup,
)
from simdcert.z3_verifier import (
    verify_ct_mir,
    verify_gfni_spec,
    verify_lane_perm_spec,
    verify_stripmine_spec,
    verify_tile_spec,
)


def test_standalone_z3_suite_all_23_pass() -> None:
    report = run_all_z3_checks()
    assert report["all_passed"] is True
    assert report["total_checks"] == 23
    assert report["passed_checks"] == 23


def test_compile_fips197_gfni_matrix_and_inverse() -> None:
    compiled = compile_fips197_aes_gfni()
    assert compiled.matrix_u64 == AES_MAT_ZEN5
    assert compiled.imm8 == AES_IMM8
    assert compiled.all_256_verified is True
    assert compiled.is_invertible is True
    assert compiled.inverse_matrix_u64 is not None
    assert compiled.inverse_imm8 is not None
    # Verify exact algebraic roundtrip across all 256 bytes
    for x in range(256):
        y = gf2p8_affine_byte(x, compiled.matrix_u64, compiled.imm8)
        x_back = gf2p8_affine_byte(y, compiled.inverse_matrix_u64, compiled.inverse_imm8)
        assert x_back == x

    # Also test row-mask integer input path
    ident = compile_gfni_matrix([1 << j for j in range(8)], imm8=0xA5)
    assert ident.all_256_verified is True
    for x in range(256):
        assert gf2p8_affine_byte(x, ident.matrix_u64, ident.imm8) == (x ^ 0xA5)


def test_cegis_lane_fixup_synthesizer() -> None:
    avx2 = synthesize_lane_fixup(lanes=16)
    assert avx2.verified_unsat is True
    assert avx2.chunk_perm == (0, 2, 1, 3)
    assert avx2.vpermq_imm8 == 0xD8

    avx512 = synthesize_lane_fixup(lanes=32)
    assert avx512.verified_unsat is True
    assert avx512.chunk_perm == (0, 2, 4, 6, 1, 3, 5, 7)
    assert avx512.vpermq_imm8 is None


def test_z3_verifiers_accept_sound_and_reject_bugs() -> None:
    # SC1 vs BUG1
    assert verify_stripmine_spec(StripMineSpec(37, 16, TailPolicy.MASKZ)).verified is True
    v_bug1 = verify_stripmine_spec(StripMineSpec(37, 16, TailPolicy.UNMASKED))
    assert v_bug1.verified is False and v_bug1.status == "refuted_sat"

    # SC2 vs BUG2
    assert (
        verify_lane_perm_spec(
            LanePermSpec(ISATarget.ARM_NEON, ISATarget.X86_AVX2, 16, chunk_perm=(0, 2, 1, 3))
        ).verified
        is True
    )
    v_bug2 = verify_lane_perm_spec(
        LanePermSpec(ISATarget.ARM_NEON, ISATarget.X86_AVX2, 16, chunk_perm=(0, 1, 2, 3))
    )
    assert v_bug2.verified is False and v_bug2.status == "refuted_sat"
    v_wrap = verify_lane_perm_spec(
        LanePermSpec(
            ISATarget.ARM_NEON,
            ISATarget.X86_AVX2,
            16,
            narrow_mode=NarrowMode.WRAPPING,
            chunk_perm=(0, 2, 1, 3),
        )
    )
    assert v_wrap.verified is False and v_wrap.status == "refuted_sat"

    # SC3 vs BUG3
    assert verify_gfni_spec(GFNISpec(AES_MAT_ZEN5, AES_IMM8, invert_in_gf256=True)).verified is True
    v_bug3 = verify_gfni_spec(GFNISpec(AES_MAT_BUG3_REVERSED, AES_IMM8, invert_in_gf256=True))
    assert v_bug3.verified is False and v_bug3.status == "refuted_sat"

    # SC4 vs BUG4a & BUG4b
    assert verify_tile_spec(TileSpec(17, 33, 19, 4, 16, clamped=True)).verified is True
    v_b4a = verify_tile_spec(TileSpec(17, 33, 19, 16, 16, clamped=False))
    assert v_b4a.verified is False and v_b4a.counterexample["oob_idx"] == 17
    v_b4b = verify_tile_spec(
        TileSpec(17, 33, 19, 4, 16, clamped=True, fp_mode=FPMode.FAST_MATH_REASSOC)
    )
    assert v_b4b.verified is False and v_b4b.logic == "QF_FP"

    # SC5 vs BUG5
    assert (
        verify_ct_mir(
            [MOp("gfni_affineinv", SecLevel.PUBLIC, SecLevel.PUBLIC, SecLevel.SECRET)]
        ).verified
        is True
    )
    v_bug5 = verify_ct_mir([MOp("tbox_lookup", SecLevel.SECRET, SecLevel.PUBLIC, SecLevel.SECRET)])
    assert v_bug5.verified is False and v_bug5.status == "refuted_sat"
