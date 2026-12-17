"""SIMDCert v1.0.0 — 4-Way Semantic-Fidelity Verifier & Tamper-Evident Certificate Checker.

Verifies bit-exact parity across all four independent oracles:
  1. Lean 4.37.0 kernel-reduced `artifacts/golden_vectors.json` (+ `.sha256`)
  2. Zen 5 AVX-512F + GFNI native DLL (`artifacts/build/simdcert_avx512.dll`)
  3. Z3 SMT solver (`QF_LIA` / `QF_BV` / `QF_FP`)
  4. Executable Python `ParamVecIR` / MIR + Fixsliced AES-128 reference interpreter
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from simdcert.ir import (
    GFNISpec,
    ISATarget,
    LanePermSpec,
    StripMineSpec,
    TailPolicy,
    canonical_sha256,
)
from simdcert.mir_interp import (
    AES_IMM8,
    AES_MAT_BUG3_REVERSED,
    AES_MAT_ZEN5,
    avx2_packs_epi32,
    avx512_packs_epi32,
    fips197_sbox_byte,
    fixsliced_aes128_encrypt_block,
    gf2p8_affine_byte,
    neon_vqmovn,
    strip_mine_reduce_i32,
    vgf2p8_affineinv_byte,
)
from simdcert.native_bridge import NativeBridge, get_native_bridge
from simdcert.z3_verifier import verify_gfni_spec, verify_lane_perm_spec, verify_stripmine_spec


@dataclass(frozen=True)
class FourWayParityReport:
    """Result of 4-way bit-exact parity verification."""

    passed: bool
    golden_sha256: str
    golden_sha256_matches_sidecar: bool
    native_sha256_matches_hashlib: bool
    checks_total: int
    checks_passed: int
    mismatches: tuple[str, ...]
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_golden_4way(
    golden_path: Path | str | None = None,
    bridge: NativeBridge | None = None,
) -> FourWayParityReport:
    """Run complete 4-way semantic-fidelity verification against `golden_vectors.json`."""
    repo_root = Path(__file__).resolve().parents[2]
    gv_path = (
        Path(golden_path)
        if golden_path is not None
        else (repo_root / "artifacts" / "golden_vectors.json")
    )
    raw_bytes = gv_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()

    sidecar_path = gv_path.with_suffix(".json.sha256")
    sidecar_ok = False
    if sidecar_path.is_file():
        expected_sha = sidecar_path.read_text(encoding="utf-8").strip().split()[0].lower()
        sidecar_ok = expected_sha == actual_sha

    gv = json.loads(raw_bytes.decode("utf-8"))
    dll = bridge if bridge is not None else get_native_bridge()
    native_sha_ok = dll.sha256_canonical(raw_bytes) == actual_sha

    mismatches: list[str] = []
    checks_total = 0
    checks_passed = 0

    def _record(label: str, ok: bool, detail: str = "") -> None:
        nonlocal checks_total, checks_passed
        checks_total += 1
        if ok:
            checks_passed += 1
        else:
            mismatches.append(f"{label}: {detail}")

    # Sidecar + native SHA-256 parity
    _record("golden_sha256_sidecar", sidecar_ok, f"actual={actual_sha}")
    _record("native_sha256_parity", native_sha_ok, "DLL SHA-256 != hashlib.sha256")

    # 1. SC1: VLA strip-mine reduction across all golden lengths (Lean == DLL == MIR == Z3)
    z3_sc1 = verify_stripmine_spec(
        StripMineSpec(n_elems=37, vl_max=16, tail_policy=TailPolicy.MASKZ)
    )
    _record("SC1_z3_unsat", z3_sc1.verified, z3_sc1.status)
    sc1_cases = gv["sc1_stripmine"]["cases"]
    for case in sc1_cases:
        n_val = int(case["n"])
        data = [int(v) for v in case["vals"]]
        lean_sum = int(case["scalar_sum"])
        lean_vl4 = int(case["vl4_sum"])
        lean_vl8 = int(case["vl8_sum"])
        lean_vl16 = int(case["vl16_sum"])
        mir_vl4 = strip_mine_reduce_i32(data, vl_max=4, tail_policy=TailPolicy.MASKZ)
        mir_vl8 = strip_mine_reduce_i32(data, vl_max=8, tail_policy=TailPolicy.MASKZ)
        mir_vl16 = strip_mine_reduce_i32(data, vl_max=16, tail_policy=TailPolicy.MASKZ)
        dll_sum = dll.vla_stripmine_reduce_i32(data)
        _record(
            f"SC1_N={n_val}",
            lean_sum
            == lean_vl4
            == lean_vl8
            == lean_vl16
            == mir_vl4
            == mir_vl8
            == mir_vl16
            == dll_sum,
            f"lean={lean_sum} mir={mir_vl16} dll={dll_sum}",
        )

    # 2. SC2: AVX2 (16-lane) & AVX-512 (32-lane) packs_epi32 + fixup vs Neon vqmovn + BUG2 raw
    z3_sc2_16 = verify_lane_perm_spec(
        LanePermSpec(ISATarget.ARM_NEON, ISATarget.X86_AVX2, 16, chunk_perm=(0, 2, 1, 3))
    )
    z3_sc2_32 = verify_lane_perm_spec(
        LanePermSpec(
            ISATarget.ARM_NEON, ISATarget.X86_AVX512_GFNI, 32, chunk_perm=(0, 2, 4, 6, 1, 3, 5, 7)
        )
    )
    _record("SC2_z3_avx2_unsat", z3_sc2_16.verified, z3_sc2_16.status)
    _record("SC2_z3_avx512_unsat", z3_sc2_32.verified, z3_sc2_32.status)

    sc2 = gv["sc2_lane_perm_saturating"]
    a16 = [int(v) for v in sc2["a_i32"]]
    b16 = [int(v) for v in sc2["b_i32"]]
    lean_neon32 = [int(v) for v in sc2["neon_vqmovn_32"]]
    lean_fixed32 = [int(v) for v in sc2["avx512_fixed_packs_32"]]
    lean_raw32 = [int(v) for v in sc2["avx512_raw_packs_32"]]
    mir_neon32 = neon_vqmovn(a16, b16)
    mir_fixed32 = avx512_packs_epi32(a16, b16, apply_permutexvar=True)
    mir_raw32 = avx512_packs_epi32(a16, b16, apply_permutexvar=False)
    dll_fixed32 = dll.sat_narrow_i32_i16_avx512(a16, b16, apply_fixup=True)
    dll_raw32 = dll.sat_narrow_i32_i16_avx512(a16, b16, apply_fixup=False)
    _record(
        "SC2_avx512_fixed32_4way",
        lean_neon32 == lean_fixed32 == mir_neon32 == mir_fixed32 == dll_fixed32,
        f"lean={lean_fixed32[:8]} dll={dll_fixed32[:8]}",
    )
    _record(
        "SC2_avx512_raw32_parity",
        lean_raw32 == mir_raw32 == dll_raw32 and dll_raw32[4] != lean_neon32[4],
        f"raw4={dll_raw32[4]} neon4={lean_neon32[4]}",
    )

    a8 = [i + 1 for i in range(8)]
    b8 = [100 + i for i in range(8)]
    mir_neon16 = neon_vqmovn(a8, b8)
    mir_fixed16 = avx2_packs_epi32(a8, b8, apply_vpermq_0xd8=True)
    mir_raw16 = avx2_packs_epi32(a8, b8, apply_vpermq_0xd8=False)
    dll_fixed16 = dll.sat_narrow_i32_i16_avx2(a8, b8, apply_fixup=True)
    dll_raw16 = dll.sat_narrow_i32_i16_avx2(a8, b8, apply_fixup=False)
    _record(
        "SC2_avx2_fixed16_3way",
        mir_neon16 == mir_fixed16 == dll_fixed16,
        f"mir={mir_fixed16} dll={dll_fixed16}",
    )
    _record(
        "SC2_bug2_lane4_4way",
        dll_raw16[4] == mir_raw16[4] == int(sc2["bug2_lane4_raw_packs"]) == 100
        and dll_fixed16[4] == int(sc2["bug2_lane4_neon"]) == 5,
        f"raw4={dll_raw16[4]} fixed4={dll_fixed16[4]}",
    )

    # 3. SC3: All 256 bytes Zen 5 GFNI AES S-box + BUG3 reversed matrix + Hexacode H6 on hardware
    z3_sc3 = verify_gfni_spec(GFNISpec(AES_MAT_ZEN5, AES_IMM8, invert_in_gf256=True))
    _record("SC3_z3_fips197_unsat", z3_sc3.verified, z3_sc3.status)

    sc3 = gv["sc3_gfni_aes_fixsliced"]
    lean_sbox = [int(v) for v in sc3["sbox_256"]]
    all_bytes = bytes(range(256))
    dll_sbox = list(dll.gfni_aes_sbox_batch(all_bytes, AES_MAT_ZEN5, AES_IMM8))
    mir_sbox = [vgf2p8_affineinv_byte(i, AES_MAT_ZEN5, AES_IMM8) for i in range(256)]
    fips_sbox = [fips197_sbox_byte(i) for i in range(256)]
    _record(
        "SC3_aes_sbox_256_4way",
        lean_sbox == dll_sbox == mir_sbox == fips_sbox,
        "256-byte AES S-box mismatch across Lean/DLL/MIR/FIPS-197",
    )

    # BUG3 hardware parity check on 0xD7, 0x00, 0xFF
    dll_bug3_d7 = dll.gfni_affine_batch(bytes([0xD7]), AES_MAT_BUG3_REVERSED, AES_IMM8)[0]
    dll_spec_d7 = dll.gfni_affine_batch(bytes([0xD7]), AES_MAT_ZEN5, AES_IMM8)[0]
    mir_bug3_d7 = gf2p8_affine_byte(0xD7, AES_MAT_BUG3_REVERSED, AES_IMM8)
    _record(
        "SC3_bug3_0xD7_4way",
        dll_bug3_d7 == mir_bug3_d7 == int(sc3["bug3_d7_reversed"]) == 0x44
        and dll_spec_d7 == int(sc3["bug3_d7_zen5"]) == 0x87,
        f"dll_bug3=0x{dll_bug3_d7:02X} dll_spec=0x{dll_spec_d7:02X}",
    )

    # Hexacode H6 sample parity hardware verification on Zen 5 GFNI DLL
    h6_inputs = bytes(int(v) for v in sc3["h6_sample_inputs"])
    h6_lean_par = [int(v) for v in sc3["h6_sample_parities"]]
    h6_dll_par = list(dll.gfni_affine_batch(h6_inputs, 0x293E263B1A2F0000, 0x00))
    _record(
        "SC3_hexacode_h6_hw_parity",
        h6_dll_par == h6_lean_par,
        f"lean={h6_lean_par} dll={h6_dll_par}",
    )

    # 4. SC3 + SC5: FIPS-197 AES-128 KATs (App. B & C.1) across Lean == DLL == Fixsliced
    kats = (
        (
            "FIPS197_Appendix_B",
            "3243f6a8885a308d313198a2e0370734",
            "2b7e151628aed2a6abf7158809cf4f3c",
            str(sc3["fips197_appendix_b_ct_hex"]).lower(),
        ),
        (
            "FIPS197_Appendix_C1",
            "00112233445566778899aabbccddeeff",
            "000102030405060708090a0b0c0d0e0f",
            str(sc3["fips197_appendix_c1_ct_hex"]).lower(),
        ),
    )
    for name, pt_hex, key_hex, lean_ct in kats:
        pt = bytes.fromhex(pt_hex)
        key = bytes.fromhex(key_hex)
        dll_ct = dll.gfni_aes128_encrypt_block(pt, key).hex()
        fix_ct = fixsliced_aes128_encrypt_block(pt, key).hex()
        _record(
            f"AES128_KAT_{name}",
            lean_ct == dll_ct == fix_ct,
            f"lean={lean_ct} dll={dll_ct} fixsliced={fix_ct}",
        )

    # 5. SC4: Hardware FP32 reassociation witness at 2^24 matches Lean & Z3
    sc4 = gv["sc4_mlir_tile_fp32"]
    hw_lhs, hw_rhs = dll.fp32_reassoc_witness()
    _record(
        "SC4_fp32_reassoc_hw_witness",
        hw_lhs == float(sc4["fp32_reassoc_lhs"])
        and hw_rhs == float(sc4["fp32_reassoc_rhs"])
        and hw_lhs != hw_rhs,
        f"lhs={hw_lhs} rhs={hw_rhs}",
    )

    return FourWayParityReport(
        passed=(len(mismatches) == 0),
        golden_sha256=actual_sha,
        golden_sha256_matches_sidecar=sidecar_ok,
        native_sha256_matches_hashlib=native_sha_ok,
        checks_total=checks_total,
        checks_passed=checks_passed,
        mismatches=tuple(mismatches),
        details={
            "cpuid_features": dll.feature_flags(),
            "aes_sbox_bytes_checked": 256,
            "stripmine_lengths_checked": len(sc1_cases),
        },
    )


def verify_cert(cert: dict[str, Any]) -> tuple[bool, str]:
    """Fail-closed tamper verification of a SIMDCert JSON certificate."""
    required = (
        "schema",
        "kernel_id",
        "spec",
        "z3_verdicts",
        "lean_certificate",
        "verified",
        "cert_sha256",
    )
    for k in required:
        if k not in cert:
            return False, f"Missing required certificate field: {k}"
    if cert["schema"] != "simdcert.certificate.v1":
        return False, f"Unsupported certificate schema: {cert['schema']}"
    if not cert["verified"]:
        return False, "Certificate marks verified=false (fail-closed)"

    payload = {k: v for k, v in cert.items() if k != "cert_sha256"}
    expected_sha = canonical_sha256(payload)
    if cert["cert_sha256"] != expected_sha:
        return (
            False,
            f"Certificate SHA-256 tamper mismatch: got {cert['cert_sha256']} != {expected_sha}",
        )

    lean_code = str(cert["lean_certificate"])
    for forbidden in ("sorry", "native_decide", "bv_decide", "axiom ", "admit"):
        if forbidden in lean_code:
            return False, f"Forbidden token `{forbidden}` in Lean certificate"

    return True, "verified"
