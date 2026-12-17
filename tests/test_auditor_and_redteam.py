"""Auditor tests (C++/GFNI, MLIR, WASM SIMD128) and 12/12 adversarial red-team gates."""

from __future__ import annotations

from pathlib import Path

from simdcert.auditor import (
    audit_intrinsic_source,
    audit_mlir_source,
    audit_wasm_bytes,
    strip_cpp_comments,
)
from simdcert.ir import (
    FPMode,
    GFNISpec,
    ISATarget,
    KernelSpec,
    LanePermSpec,
    MOp,
    NarrowMode,
    SecLevel,
    StripMineSpec,
    TailPolicy,
    TileSpec,
)
from simdcert.mir_interp import AES_IMM8, AES_MAT_BUG3_REVERSED, AES_MAT_ZEN5
from simdcert.shim import certify_kernel, verify_cert


def _build_synthetic_simd128_wasm() -> bytes:
    """Build a valid minimal WebAssembly v1 module containing SIMD128 (0xFD) instructions."""
    # Type section: 1 func () -> ()
    type_sec = bytes([1, 4, 1, 0x60, 0, 0])
    # Function section: 1 func of type 0
    func_sec = bytes([3, 2, 1, 0])
    # Export section: export "simd_dot" -> func 0
    exp_name = b"simd_dot"
    exp_body = bytes([1, len(exp_name)]) + exp_name + bytes([0x00, 0x00])
    exp_sec = bytes([7, len(exp_body)]) + exp_body
    # Code section: 1 body with v128.const + v128.const + i32x4.dot_i16x8_s + drop + end
    instrs = (
        bytes([0xFD, 0x0C])
        + bytes(16)  # v128.const 0
        + bytes([0xFD, 0x0C])
        + bytes(16)  # v128.const 0
        + bytes([0xFD, 0xBA, 0x01])  # i32x4.dot_i16x8_s (ULEB128 0xBA = 0xBA 0x01)
        + bytes([0x1A, 0x0B])  # drop; end
    )
    func_body = bytes([0]) + instrs  # 0 local groups
    code_payload = bytes([1, len(func_body)]) + func_body
    code_sec = bytes([10, len(code_payload)]) + code_payload
    return b"\x00asm\x01\x00\x00\x00" + type_sec + func_sec + exp_sec + code_sec


def test_comment_stripping_and_synthetic_wasm_audit() -> None:
    src = """
    // _mm512_packs_epi32(a, b); commented out
    /* _mm256_packs_epi32(x, y); block comment */
    __m512i v = _mm512_maskz_loadu_epi32(k, ptr);
    """
    clean = strip_cpp_comments(src)
    assert "_mm512_packs_epi32" not in clean
    rep = audit_intrinsic_source(src)
    assert rep.passed is True
    assert rep.intrinsic_count == 1

    wasm_rep = audit_wasm_bytes(_build_synthetic_simd128_wasm(), "synthetic.wasm")
    assert wasm_rep.passed is True
    assert wasm_rep.metadata["exports"] == ["simd_dot"]
    assert wasm_rep.intrinsic_breakdown.get("i32x4.dot_i16x8_s") == 1
    assert wasm_rep.intrinsic_breakdown.get("v128.const") == 2


def test_certify_and_verify_roundtrip(tmp_path: Path) -> None:
    spec = KernelSpec(
        kernel_id="zen5_aes128_certified",
        kind="aes128_ct",
        src_isa=ISATarget.ARM_NEON,
        dst_isa=ISATarget.X86_AVX512_GFNI,
        stripmine=StripMineSpec(64, 16, TailPolicy.MASKZ),
        lane_perm=LanePermSpec(
            ISATarget.ARM_NEON, ISATarget.X86_AVX512_GFNI, 32, chunk_perm=(0, 2, 4, 6, 1, 3, 5, 7)
        ),
        gfni=GFNISpec(AES_MAT_ZEN5, AES_IMM8, invert_in_gf256=True),
        tile=TileSpec(17, 33, 19, 4, 16, clamped=True),
        mir_ops=(MOp("gfni_affineinv", SecLevel.PUBLIC, SecLevel.PUBLIC, SecLevel.SECRET),),
    )
    out_lean = tmp_path / "cert.lean"
    cert = certify_kernel(spec, out_lean_path=out_lean)
    assert cert["verified"] is True
    assert out_lean.is_file()
    ok, msg = verify_cert(cert)
    assert ok is True and msg == "verified"


def test_adversarial_redteam_all_12_attacks_blocked() -> None:
    """Verify ATK-01..ATK-12 are all rejected fail-closed."""
    # ATK-01: Unmasked VLA tail load (BUG1)
    c1 = certify_kernel(
        KernelSpec(
            "atk01",
            "stripmine",
            ISATarget.RISCV_RVV,
            ISATarget.X86_AVX512_GFNI,
            stripmine=StripMineSpec(37, 16, TailPolicy.UNMASKED),
        )
    )
    assert c1["verified"] is False

    # ATK-02: Tail-agnostic VLA policy leaking arbitrary inactive lanes
    c2 = certify_kernel(
        KernelSpec(
            "atk02",
            "stripmine",
            ISATarget.RISCV_RVV,
            ISATarget.X86_AVX512_GFNI,
            stripmine=StripMineSpec(37, 16, TailPolicy.TAIL_AGNOSTIC),
        )
    )
    assert c2["verified"] is False

    # ATK-03: Zero vector length VL=0 (non-termination)
    c3 = certify_kernel(
        KernelSpec(
            "atk03",
            "stripmine",
            ISATarget.ARM_SVE,
            ISATarget.X86_AVX512_GFNI,
            stripmine=StripMineSpec(16, 0, TailPolicy.MASKZ),
        )
    )
    assert c3["verified"] is False

    # ATK-04: Raw AVX2 packs_epi32 without vpermq 0xD8 (BUG2)
    c4 = certify_kernel(
        KernelSpec(
            "atk04",
            "narrow_perm",
            ISATarget.ARM_NEON,
            ISATarget.X86_AVX2,
            lane_perm=LanePermSpec(
                ISATarget.ARM_NEON, ISATarget.X86_AVX2, 16, chunk_perm=(0, 1, 2, 3)
            ),
        )
    )
    assert c4["verified"] is False

    # ATK-05: Wrapping narrowing masquerading as saturating narrow
    c5 = certify_kernel(
        KernelSpec(
            "atk05",
            "narrow_perm",
            ISATarget.ARM_NEON,
            ISATarget.X86_AVX2,
            lane_perm=LanePermSpec(
                ISATarget.ARM_NEON,
                ISATarget.X86_AVX2,
                16,
                narrow_mode=NarrowMode.WRAPPING,
                chunk_perm=(0, 2, 1, 3),
            ),
        )
    )
    assert c5["verified"] is False

    # ATK-06: Reversed LSB-row-first GFNI AES matrix (BUG3)
    c6 = certify_kernel(
        KernelSpec(
            "atk06",
            "gfni",
            ISATarget.SCALAR,
            ISATarget.X86_AVX512_GFNI,
            gfni=GFNISpec(AES_MAT_BUG3_REVERSED, AES_IMM8, invert_in_gf256=True),
        )
    )
    assert c6["verified"] is False

    # ATK-07: Wrong GFNI imm8 (0x62 instead of 0x63)
    c7 = certify_kernel(
        KernelSpec(
            "atk07",
            "gfni",
            ISATarget.SCALAR,
            ISATarget.X86_AVX512_GFNI,
            gfni=GFNISpec(AES_MAT_ZEN5, 0x62, invert_in_gf256=True),
        )
    )
    assert c7["verified"] is False

    # ATK-08: Unclamped MLIR register tile OOB (BUG4a)
    c8 = certify_kernel(
        KernelSpec(
            "atk08",
            "mlir_tile",
            ISATarget.SCALAR,
            ISATarget.X86_AVX512_GFNI,
            tile=TileSpec(17, 17, 16, 16, 16, clamped=False),
        )
    )
    assert c8["verified"] is False

    # ATK-09: Signed int32 stride overflow in MLIR tile
    c9 = certify_kernel(
        KernelSpec(
            "atk09",
            "mlir_tile",
            ISATarget.SCALAR,
            ISATarget.X86_AVX512_GFNI,
            tile=TileSpec(65536, 65536, 1, 4, 16, clamped=True, index_bits=32),
        )
    )
    assert c9["verified"] is False

    # ATK-10: MLIR fastmath<reassoc> FP32 reassociation beyond 2^24 (BUG4b)
    c10 = certify_kernel(
        KernelSpec(
            "atk10",
            "mlir_tile",
            ISATarget.SCALAR,
            ISATarget.X86_AVX512_GFNI,
            tile=TileSpec(16, 16, 16, 4, 16, clamped=True, fp_mode=FPMode.FAST_MATH_REASSOC),
        )
    )
    assert c10["verified"] is False
    mlir_rep = audit_mlir_source("arith.addf %a, %b fastmath<reassoc> : f32")
    assert mlir_rep.passed is False

    # ATK-11: Secret-indexed AES T-box lookup violating SC5 CT non-interference (BUG5)
    c11 = certify_kernel(
        KernelSpec(
            "atk11",
            "aes128_ct",
            ISATarget.SCALAR,
            ISATarget.X86_AVX512_GFNI,
            mir_ops=(MOp("tbox_lookup", SecLevel.SECRET, SecLevel.PUBLIC, SecLevel.SECRET),),
        )
    )
    assert c11["verified"] is False
    cpp_tbox = audit_intrinsic_source("uint32_t v = Te0[pt ^ secret_key];")
    assert cpp_tbox.passed is False

    # ATK-12: Certificate JSON tampering & sorry-token smuggling
    valid = certify_kernel(
        KernelSpec(
            "atk12_base",
            "stripmine",
            ISATarget.RISCV_RVV,
            ISATarget.X86_AVX512_GFNI,
            stripmine=StripMineSpec(37, 16, TailPolicy.MASKZ),
        )
    )
    assert verify_cert(valid)[0] is True
    tampered = dict(valid)
    tampered["kernel_id"] = "atk12_forged"
    assert verify_cert(tampered)[0] is False
    sorry_smuggled = dict(valid)
    sorry_smuggled["lean_certificate"] = "theorem fake : False := by sorry"
    assert verify_cert(sorry_smuggled)[0] is False
