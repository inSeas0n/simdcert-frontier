"""SIMDCert v1.0.0 — Drop-In Public Certification & Audit Shim."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from simdcert.auditor import (
    AuditReport,
    audit_intrinsic_file,
    audit_intrinsic_source,
    audit_lattice_simd_readonly,
    audit_mlir_file,
    audit_mlir_source,
    audit_wasm_file,
)
from simdcert.ir import KernelSpec, canonical_sha256
from simdcert.lean_emitter import emit_lean_certificate
from simdcert.synthesizer import (
    CompiledGFNIMatrix,
    SynthesizedLaneFixup,
    compile_fips197_aes_gfni,
    compile_gfni_matrix,
    synthesize_lane_fixup,
)
from simdcert.verify import FourWayParityReport, verify_cert, verify_golden_4way
from simdcert.z3_verifier import verify_kernel_spec


def certify_kernel(spec: KernelSpec, out_lean_path: Path | str | None = None) -> dict[str, Any]:
    """Verify `spec` across Z3 SC1-SC5 and emit a tamper-evident Lean 4.37.0 certificate.

    Fail-closed: if any Z3 check fails or returns `unknown`, returns `verified=False` with
    concrete counterexamples and refuses to emit a green certificate.
    """
    verdicts = verify_kernel_spec(spec)
    all_ok = bool(verdicts) and all(v.verified for v in verdicts)
    lean_code = emit_lean_certificate(spec) if all_ok else ""
    if all_ok and out_lean_path is not None:
        Path(out_lean_path).write_text(lean_code, encoding="utf-8", newline="\n")

    body: dict[str, Any] = {
        "schema": "simdcert.certificate.v1",
        "kernel_id": spec.kernel_id,
        "spec": spec.to_canonical_dict(),
        "spec_sha256": spec.digest_sha256(),
        "z3_verdicts": [asdict(v) for v in verdicts],
        "lean_certificate": lean_code,
        "verified": all_ok,
    }
    body["cert_sha256"] = canonical_sha256(body)
    return body


__all__ = [
    "AuditReport",
    "CompiledGFNIMatrix",
    "FourWayParityReport",
    "KernelSpec",
    "SynthesizedLaneFixup",
    "audit_intrinsic_file",
    "audit_intrinsic_source",
    "audit_lattice_simd_readonly",
    "audit_mlir_file",
    "audit_mlir_source",
    "audit_wasm_file",
    "certify_kernel",
    "compile_fips197_aes_gfni",
    "compile_gfni_matrix",
    "synthesize_lane_fixup",
    "verify_cert",
    "verify_golden_4way",
]


def _check_exports(rows: Sequence[int]) -> CompiledGFNIMatrix:  # pragma: no cover
    return compile_gfni_matrix(rows)
