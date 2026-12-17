"""Sequential Lean 4.37.0 axiom audit, 10/10 negative controls, and emitted-cert compilation."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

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
from simdcert.lean_emitter import emit_lean_certificate
from simdcert.mir_interp import AES_IMM8, AES_MAT_ZEN5

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"


def _find_lake() -> str:
    found = shutil.which("lake")
    if found:
        return found
    elan_lake = Path.home() / ".elan" / "bin" / ("lake.exe" if os.name == "nt" else "lake")
    if elan_lake.is_file():
        return str(elan_lake)
    raise FileNotFoundError("Lean `lake` executable not found on PATH or in ~/.elan/bin")


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIPPO_TELEMETRY"] = "0"
    env["CONNECTOME_DISABLE_LEDGER"] = "1"
    return env


def test_verify_axioms_zero_forbidden_zero_classical_choice() -> None:
    lake = _find_lake()
    proc = subprocess.run(
        [
            lake,
            "env",
            "lean",
            "-D",
            "warningAsError=true",
            "-D",
            "warn.sorry=true",
            "VerifyAxioms.lean",
        ],
        cwd=LEAN_DIR,
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"VerifyAxioms failed:\n{proc.stdout}\n{proc.stderr}"
    out = proc.stdout
    for forbidden in (
        "sorryAx",
        "Classical.choice",
        "Lean.ofReduceBool",
        "Lean.trustCompiler",
        "native_decide",
    ):
        assert forbidden not in out, f"Forbidden axiom {forbidden} found in VerifyAxioms output"
    theorem_lines = [ln for ln in out.splitlines() if ln.startswith("'SIMDCert.")]
    assert len(theorem_lines) >= 78


def test_all_10_negative_controls_fail_kernel_elaboration() -> None:
    lake = _find_lake()
    neg_files = sorted((LEAN_DIR / "neg").glob("neg_*.lean"))
    assert len(neg_files) == 10
    for nf in neg_files:
        proc = subprocess.run(
            [
                lake,
                "env",
                "lean",
                "-D",
                "warningAsError=true",
                "-D",
                "warn.sorry=true",
                str(nf),
            ],
            cwd=LEAN_DIR,
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Negative control {nf.name} unexpectedly passed!"


def test_emitted_lean_certificate_elaborates_cleanly(tmp_path: Path) -> None:
    lake = _find_lake()
    spec = KernelSpec(
        kernel_id="pytest_cert_demo",
        kind="aes128_ct",
        src_isa=ISATarget.RISCV_RVV,
        dst_isa=ISATarget.X86_AVX512_GFNI,
        stripmine=StripMineSpec(37, 16, TailPolicy.MASKZ),
        lane_perm=LanePermSpec(
            ISATarget.ARM_NEON, ISATarget.X86_AVX512_GFNI, 32, chunk_perm=(0, 2, 4, 6, 1, 3, 5, 7)
        ),
        gfni=GFNISpec(AES_MAT_ZEN5, AES_IMM8, invert_in_gf256=True),
        tile=TileSpec(17, 33, 19, 4, 16, clamped=True),
        mir_ops=(MOp("gfni_affineinv", SecLevel.PUBLIC, SecLevel.PUBLIC, SecLevel.SECRET),),
    )
    cert_file = tmp_path / "EmittedCert.lean"
    cert_file.write_text(emit_lean_certificate(spec), encoding="utf-8", newline="\n")
    proc = subprocess.run(
        [
            lake,
            "env",
            "lean",
            "-D",
            "warningAsError=true",
            "-D",
            "warn.sorry=true",
            str(cert_file),
        ],
        cwd=LEAN_DIR,
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Emitted Lean cert failed:\n{proc.stdout}\n{proc.stderr}"
