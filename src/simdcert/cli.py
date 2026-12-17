"""SIMDCert v1.0.0 — Command-Line Interface (`simdcert`)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from simdcert.auditor import (
    audit_intrinsic_file,
    audit_lattice_simd_readonly,
    audit_mlir_file,
    audit_wasm_file,
)
from simdcert.synthesizer import compile_fips197_aes_gfni, synthesize_lane_fixup
from simdcert.verify import verify_cert, verify_golden_4way


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="simdcert",
        description="SIMDCert v1.0.0 — Proof-Carrying Cross-ISA SIMD, GFNI & MLIR Certifier",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Strictly read-only audit of C++/MLIR/WASM/dir")
    p_audit.add_argument("target", type=Path)
    p_audit.add_argument(
        "--kind",
        choices=("auto", "cpp", "mlir", "wasm", "dir"),
        default="auto",
    )

    p_gfni = sub.add_parser("compile-gfni", help="Compile FIPS-197 AES GF(2) matrix for Zen 5 GFNI")
    p_gfni.add_argument("--preset", choices=("fips197",), default="fips197")

    p_synth = sub.add_parser("synth-fixup", help="CEGIS-synthesize minimal packs_epi32 fixup perm")
    p_synth.add_argument("--lanes", type=int, choices=(16, 32), default=16)

    p_golden = sub.add_parser("verify-golden", help="Run 4-way semantic-fidelity verification")
    p_golden.add_argument("--golden", type=Path, default=None)

    p_vcert = sub.add_parser("verify-cert", help="Verify a SIMDCert JSON certificate fail-closed")
    p_vcert.add_argument("cert_path", type=Path)

    args = parser.parse_args(argv)

    if args.cmd == "audit":
        target: Path = args.target
        kind = args.kind
        if kind == "auto":
            if target.is_dir():
                kind = "dir"
            elif target.suffix.lower() == ".wasm":
                kind = "wasm"
            elif target.suffix.lower() == ".mlir":
                kind = "mlir"
            else:
                kind = "cpp"
        if kind == "dir":
            rep = audit_lattice_simd_readonly(target)
        elif kind == "wasm":
            rep = audit_wasm_file(target)
        elif kind == "mlir":
            rep = audit_mlir_file(target)
        else:
            rep = audit_intrinsic_file(target)
        print(json.dumps(rep.to_dict(), indent=2, sort_keys=True))
        return 0 if rep.passed else 1

    if args.cmd == "compile-gfni":
        res = compile_fips197_aes_gfni()
        out = asdict(res)
        out["matrix_hex"] = f"0x{res.matrix_u64:016X}"
        out["imm8_hex"] = f"0x{res.imm8:02X}"
        if res.inverse_matrix_u64 is not None:
            out["inverse_matrix_hex"] = f"0x{res.inverse_matrix_u64:016X}"
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if res.all_256_verified else 1

    if args.cmd == "synth-fixup":
        syn = synthesize_lane_fixup(lanes=args.lanes)
        out = asdict(syn)
        if syn.vpermq_imm8 is not None:
            out["vpermq_imm8_hex"] = f"0x{syn.vpermq_imm8:02X}"
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if syn.verified_unsat else 1

    if args.cmd == "verify-golden":
        parity = verify_golden_4way(args.golden)
        print(json.dumps(parity.to_dict(), indent=2, sort_keys=True))
        return 0 if parity.passed else 1

    if args.cmd == "verify-cert":
        cert = json.loads(args.cert_path.read_text(encoding="utf-8"))
        ok, msg = verify_cert(cert)
        print(json.dumps({"verified": ok, "message": msg}, indent=2, sort_keys=True))
        return 0 if ok else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
