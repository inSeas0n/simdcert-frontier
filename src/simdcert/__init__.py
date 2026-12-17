"""SIMDCert v1.0.0 — Proof-Carrying Cross-ISA SIMD, Zen 5 GFNI & MLIR Certifier."""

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
from simdcert.shim import (
    audit_intrinsic_file,
    audit_intrinsic_source,
    audit_lattice_simd_readonly,
    audit_mlir_file,
    audit_mlir_source,
    audit_wasm_file,
    certify_kernel,
    compile_fips197_aes_gfni,
    compile_gfni_matrix,
    synthesize_lane_fixup,
    verify_cert,
    verify_golden_4way,
)

__version__ = "1.0.0"

__all__ = [
    "FPMode",
    "GFNISpec",
    "ISATarget",
    "KernelSpec",
    "LanePermSpec",
    "MOp",
    "NarrowMode",
    "SecLevel",
    "StripMineSpec",
    "TailPolicy",
    "TileSpec",
    "__version__",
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
