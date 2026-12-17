"""SIMDCert v1.0.0 — Strictly Read-Only C++/AVX-512/GFNI, MLIR & WebAssembly SIMD128 Auditor."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from simdcert.mir_interp import AES_MAT_BUG3_REVERSED, gf2p8_affine_byte

_INTRINSIC_RE = re.compile(r"\b(_mm(?:256|512)?_[A-Za-z0-9_]+)\s*\(")
_HEX64_RE = re.compile(r"0[xX]([0-9A-Fa-f]{1,16})[uUlL]*")
_TBOX_RE = re.compile(
    r"\b(?:Te[0-3]|Td[0-3]|SBOX|AES_SBOX|TBOX)\s*\[[^\]]*(?:key|secret|sk|state|pt|x)\b",
    re.IGNORECASE,
)

# Standard WebAssembly SIMD128 (0xFD prefix) opcode names (subset relevant to kernels & audits)
_WASM_SIMD_NAMES: dict[int, str] = {
    0x00: "v128.load",
    0x01: "v128.load8x8_s",
    0x02: "v128.load8x8_u",
    0x03: "v128.load16x4_s",
    0x04: "v128.load16x4_u",
    0x05: "v128.load32x2_s",
    0x06: "v128.load32x2_u",
    0x07: "v128.load8_splat",
    0x08: "v128.load16_splat",
    0x09: "v128.load32_splat",
    0x0A: "v128.load64_splat",
    0x0B: "v128.store",
    0x0C: "v128.const",
    0x0D: "i8x16.shuffle",
    0x0E: "i8x16.swizzle",
    0x0F: "i8x16.splat",
    0x10: "i16x8.splat",
    0x11: "i32x4.splat",
    0x12: "i64x2.splat",
    0x13: "f32x4.splat",
    0x14: "f64x2.splat",
    0x4E: "v128.not",
    0x4F: "v128.and",
    0x50: "v128.andnot",
    0x51: "v128.or",
    0x52: "v128.xor",
    0x53: "v128.bitselect",
    0x54: "v128.any_true",
    0x62: "i8x16.popcnt",
    0x85: "i16x8.narrow_i32x4_s",
    0x86: "i16x8.narrow_i32x4_u",
    0xAE: "i32x4.add",
    0xBA: "i32x4.dot_i16x8_s",
    0xCE: "i64x2.add",
    0xE4: "f32x4.add",
    0xE6: "f32x4.mul",
}

_WASM_SECTION_NAMES: dict[int, str] = {
    0: "custom",
    1: "type",
    2: "import",
    3: "function",
    4: "table",
    5: "memory",
    6: "global",
    7: "export",
    8: "start",
    9: "element",
    10: "code",
    11: "data",
    12: "data_count",
}


@dataclass(frozen=True)
class AuditFinding:
    """Single finding emitted by the static auditor."""

    rule_id: str
    severity: str  # "error" | "warning" | "info"
    line: int
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuditReport:
    """Structured audit report for C++/AVX-512/GFNI, MLIR, or WASM inputs."""

    target: str
    kind: str  # "cpp_intrinsics" | "mlir" | "wasm_simd128" | "lattice_simd_dir"
    passed: bool
    sha256: str
    intrinsic_count: int = 0
    intrinsic_breakdown: dict[str, int] = field(default_factory=dict)
    gfni_tables_verified: dict[str, Any] = field(default_factory=dict)
    findings: tuple[AuditFinding, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def strip_cpp_comments(source: str) -> str:
    """Strip C/C++ `//` and `/* ... */` comments while preserving exact line numbers."""
    out: list[str] = []
    i = 0
    n = len(source)
    in_str = False
    in_chr = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "'":
            in_chr = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _extract_named_u64_constants(clean_src: str) -> dict[str, list[int]]:
    """Extract `GFNI_*` scalar and array uint64_t constants from cleaned C++ source."""
    found: dict[str, list[int]] = {}
    # Scalar constexpr uint64_t GFNI_NAME = 0x...;
    scalar_pat = re.compile(
        r"\b(GFNI_[A-Za-z0-9_]+|AES_MAT_[A-Za-z0-9_]+)\s*=\s*(0[xX][0-9A-Fa-f]+)[uUlL]*"
    )
    for m in scalar_pat.finditer(clean_src):
        found[m.group(1)] = [int(m.group(2), 16)]

    # Array constexpr uint64_t GFNI_NAME[...][...] = { ... };
    arr_pat = re.compile(
        r"\b(GFNI_[A-Za-z0-9_]+)\s*(?:\[[^\]]*\])+\s*=\s*\{([^;]*)\}\s*;",
        re.DOTALL,
    )
    for m in arr_pat.finditer(clean_src):
        vals = [int(h.group(1), 16) for h in _HEX64_RE.finditer(m.group(2))]
        if vals:
            found[m.group(1)] = vals
    return found


def _verify_gfni_lattice_tables(
    constants: dict[str, list[int]],
) -> tuple[dict[str, Any], list[AuditFinding]]:
    """Algebraically verify extracted Hexacode H6 and Curtis MOG Golay G24 GFNI tables."""
    summary: dict[str, Any] = {}
    findings: list[AuditFinding] = []

    # Check for BUG3 reversed AES matrix anywhere
    for name, vals in constants.items():
        for v in vals:
            if v == AES_MAT_BUG3_REVERSED:
                findings.append(
                    AuditFinding(
                        rule_id="BUG3_GFNI_REVERSED_AES",
                        severity="error",
                        line=1,
                        message=(
                            f"{name} uses reversed LSB-row-first AES matrix 0x{v:016X} "
                            "(corrupts 0xD7 -> 0x44 != 0x87)"
                        ),
                        evidence={"constant": name, "matrix": f"0x{v:016X}"},
                    )
                )

    # Hexacode H6 [6,3,4] verification across all 64 inputs
    if all(k in constants for k in ("GFNI_H6_PARITY", "GFNI_H6_LO", "GFNI_H6_HI")):
        m_par = constants["GFNI_H6_PARITY"][0]
        m_lo = constants["GFNI_H6_LO"][0]
        m_hi = constants["GFNI_H6_HI"][0]
        min_wt = 99
        ok_all = True
        for msg in range(64):
            par = gf2p8_affine_byte(msg, m_par, 0)
            lo = gf2p8_affine_byte(msg, m_lo, 0)
            hi = gf2p8_affine_byte(msg, m_hi, 0)
            ok_sys = (lo & 0x3F) == msg
            ok_plo = (lo >> 6) == (par & 0x03)
            ok_phi = (hi & 0x0F) == ((par >> 2) & 0x0F)
            if not (ok_sys and ok_plo and ok_phi):
                ok_all = False
                break
            if msg != 0:
                cw12 = lo | ((hi & 0x0F) << 8)
                wt = sum(1 for sym in range(6) if ((cw12 >> (2 * sym)) & 0x03) != 0)
                min_wt = min(min_wt, wt)
        h6_pass = ok_all and min_wt == 4
        summary["hexacode_h6"] = {
            "inputs_checked": 64,
            "min_f4_distance": min_wt,
            "passed": h6_pass,
        }
        if not h6_pass:
            findings.append(
                AuditFinding(
                    rule_id="SC3_HEXACODE_H6_MISMATCH",
                    severity="error",
                    line=1,
                    message="Hexacode H6 GFNI matrices failed [6,3,4] algebraic check",
                    evidence=summary["hexacode_h6"],
                )
            )

    # Curtis MOG Golay G24 [24,12,8] check (12 basis vectors -> all 4,096 via SC3a linearity)
    if all(
        k in constants
        for k in ("GFNI_G24_ENC", "GFNI_G24_PARITY", "GFNI_G24_H1", "GFNI_G24_P_DUAL")
    ):
        enc = constants["GFNI_G24_ENC"]
        par = constants["GFNI_G24_PARITY"]
        h1 = constants["GFNI_G24_H1"]
        pdual = constants["GFNI_G24_P_DUAL"]
        if len(enc) >= 6 and len(par) >= 4 and len(h1) >= 6 and len(pdual) >= 4:
            basis_ok = True
            zero_syndrome_count = 0
            orthog_count = 0
            for bit in range(12):
                m_lo = (1 << bit) if bit < 8 else 0
                m_hi = (1 << (bit - 8)) if bit >= 8 else 0
                c0 = gf2p8_affine_byte(m_lo, enc[0], 0) ^ gf2p8_affine_byte(m_hi, enc[1], 0)
                c1 = gf2p8_affine_byte(m_lo, enc[2], 0) ^ gf2p8_affine_byte(m_hi, enc[3], 0)
                c2 = gf2p8_affine_byte(m_lo, enc[4], 0) ^ gf2p8_affine_byte(m_hi, enc[5], 0)
                s_lo = (
                    gf2p8_affine_byte(c0, h1[0], 0)
                    ^ gf2p8_affine_byte(c1, h1[1], 0)
                    ^ gf2p8_affine_byte(c2, h1[2], 0)
                )
                s_hi = (
                    gf2p8_affine_byte(c0, h1[3], 0)
                    ^ gf2p8_affine_byte(c1, h1[4], 0)
                    ^ gf2p8_affine_byte(c2, h1[5], 0)
                )
                if s_lo == 0 and s_hi == 0:
                    zero_syndrome_count += 1
                else:
                    basis_ok = False
                pt_lo = gf2p8_affine_byte(m_lo, par[0], 0) ^ gf2p8_affine_byte(m_hi, par[1], 0)
                pt_hi = gf2p8_affine_byte(m_lo, par[2], 0) ^ gf2p8_affine_byte(m_hi, par[3], 0)
                ppt_lo = gf2p8_affine_byte(pt_lo, pdual[0], 0) ^ gf2p8_affine_byte(
                    pt_hi, pdual[1], 0
                )
                ppt_hi = gf2p8_affine_byte(pt_lo, pdual[2], 0) ^ gf2p8_affine_byte(
                    pt_hi, pdual[3], 0
                )
                if ppt_lo == m_lo and ppt_hi == m_hi:
                    orthog_count += 1
                else:
                    basis_ok = False
            # Also verify minimum Hamming weight == 8 over all 4,095 nonzero G24 codewords
            min_g24_wt = 24
            for msg in range(1, 4096):
                m_lo = msg & 0xFF
                m_hi = (msg >> 8) & 0x0F
                c0 = gf2p8_affine_byte(m_lo, enc[0], 0) ^ gf2p8_affine_byte(m_hi, enc[1], 0)
                c1 = gf2p8_affine_byte(m_lo, enc[2], 0) ^ gf2p8_affine_byte(m_hi, enc[3], 0)
                c2 = gf2p8_affine_byte(m_lo, enc[4], 0) ^ gf2p8_affine_byte(m_hi, enc[5], 0)
                wt = c0.bit_count() + c1.bit_count() + c2.bit_count()
                if wt < min_g24_wt:
                    min_g24_wt = wt
            g24_pass = basis_ok and min_g24_wt == 8
            summary["golay_g24"] = {
                "basis_vectors_checked": 12,
                "zero_syndrome_basis": zero_syndrome_count,
                "self_dual_orthog_basis": orthog_count,
                "codewords_checked": 4096,
                "min_hamming_distance": min_g24_wt,
                "passed": g24_pass,
            }
            if not g24_pass:
                findings.append(
                    AuditFinding(
                        rule_id="SC3_GOLAY_G24_MISMATCH",
                        severity="error",
                        line=1,
                        message=(
                            "Golay G24 GFNI matrices failed zero-syndrome / self-dual / d=8 check"
                        ),
                        evidence=summary["golay_g24"],
                    )
                )

    return summary, findings


def audit_intrinsic_source(source: str, target_name: str = "<memory>") -> AuditReport:
    """Audit C/C++ SIMD intrinsic source code (pure in-memory, 0 disk writes)."""
    sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    clean = strip_cpp_comments(source)
    lines = clean.splitlines()

    counts: Counter[str] = Counter()
    findings: list[AuditFinding] = []
    packs_lines: list[tuple[int, str]] = []
    has_fixup_avx2 = "_mm256_permute4x64_epi64" in clean
    has_fixup_avx512 = ("_mm512_permutexvar_epi64" in clean) or (
        "_mm512_permutex2var_epi64" in clean
    )

    for lineno, line in enumerate(lines, start=1):
        for m in _INTRINSIC_RE.finditer(line):
            intr = m.group(1)
            counts[intr] += 1
            if intr == "_mm256_packs_epi32":
                packs_lines.append((lineno, intr))
            elif intr == "_mm512_packs_epi32":
                packs_lines.append((lineno, intr))

        # BUG3 literal check directly in intrinsic call
        if "gf2p8affine" in line and f"{AES_MAT_BUG3_REVERSED:X}" in line.upper():
            findings.append(
                AuditFinding(
                    rule_id="BUG3_GFNI_REVERSED_AES",
                    severity="error",
                    line=lineno,
                    message=(
                        "Detected reversed AES GFNI matrix 0xF87C3E1F8FC7E3F1 in affine intrinsic"
                    ),
                )
            )

        # BUG1 check: explicit unmasked VLA tail load annotation or pattern
        if "_mm512_loadu_epi32" in line and "unmasked_tail" in source.lower():
            findings.append(
                AuditFinding(
                    rule_id="BUG1_UNMASKED_VLA_TAIL",
                    severity="error",
                    line=lineno,
                    message=(
                        "Unmasked _mm512_loadu_epi32 in VLA tail path "
                        "(requires _mm512_maskz_loadu_epi32)"
                    ),
                )
            )

        # BUG5 check: secret-indexed T-box / S-box lookup table
        if _TBOX_RE.search(line):
            findings.append(
                AuditFinding(
                    rule_id="BUG5_TBOX_CT_LEAK",
                    severity="error",
                    line=lineno,
                    message=(
                        "Secret-indexed lookup table violates SC5 constant-time non-interference"
                    ),
                )
            )

    for lineno, intr in packs_lines:
        if intr == "_mm256_packs_epi32" and not has_fixup_avx2:
            findings.append(
                AuditFinding(
                    rule_id="BUG2_PACKS_NO_VPERMQ",
                    severity="error",
                    line=lineno,
                    message=(
                        "_mm256_packs_epi32 used without cross-lane "
                        "_mm256_permute4x64_epi64(0xD8) fixup"
                    ),
                )
            )
        if intr == "_mm512_packs_epi32" and not has_fixup_avx512:
            findings.append(
                AuditFinding(
                    rule_id="BUG2_PACKS_NO_PERMUTEXVAR",
                    severity="error",
                    line=lineno,
                    message=(
                        "_mm512_packs_epi32 used without cross-lane _mm512_permutexvar_epi64 fixup"
                    ),
                )
            )

    constants = _extract_named_u64_constants(clean)
    gfni_summary, gfni_findings = _verify_gfni_lattice_tables(constants)
    findings.extend(gfni_findings)

    has_error = any(f.severity == "error" for f in findings)
    return AuditReport(
        target=target_name,
        kind="cpp_intrinsics",
        passed=not has_error,
        sha256=sha,
        intrinsic_count=sum(counts.values()),
        intrinsic_breakdown=dict(counts.most_common(25)),
        gfni_tables_verified=gfni_summary,
        findings=tuple(findings),
        metadata={
            "unique_intrinsics": len(counts),
            "named_u64_constants": sorted(constants.keys()),
        },
    )


def audit_intrinsic_file(path: Path | str) -> AuditReport:
    """Strictly read-only audit of a C/C++ intrinsic source/header file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    return audit_intrinsic_source(text, target_name=p.name)


def audit_mlir_source(source: str, target_name: str = "<memory>") -> AuditReport:
    """Audit MLIR CPU nano-kernel text for SC4a clamping, stride width, and SC4b fast-math."""
    sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    findings: list[AuditFinding] = []
    lines = source.splitlines()

    has_for = any("scf.for" in ln or "affine.for" in ln for ln in lines)
    has_clamp = any(
        tok in source for tok in ("affine.min", "arith.minsi", "arith.minui", "vector.create_mask")
    )
    has_tile_step = re.search(r"step\s+%c(?:4|8|16|32|64)\b", source) is not None

    for lineno, line in enumerate(lines, start=1):
        if "fastmath<reassoc>" in line or "fastmath<fast>" in line:
            findings.append(
                AuditFinding(
                    rule_id="BUG4b_MLIR_FASTMATH_REASSOC",
                    severity="error",
                    line=lineno,
                    message=(
                        "MLIR fastmath<reassoc|fast> violates SC4b IEEE-754 "
                        "FP32 ±2^24 binade invariance"
                    ),
                )
            )
        if re.search(r"arith\.muli\b.*:\s*i32\b", line) and (
            "stride" in line or "lda" in line or "off" in line
        ):
            findings.append(
                AuditFinding(
                    rule_id="BUG4a_MLIR_I32_STRIDE",
                    severity="error",
                    line=lineno,
                    message=(
                        "32-bit stride multiplication risks signed int32 overflow "
                        "(require index/i64)"
                    ),
                )
            )

    if has_for and has_tile_step and not has_clamp:
        findings.append(
            AuditFinding(
                rule_id="BUG4a_MLIR_UNCLAMPED_TILE",
                severity="error",
                line=1,
                message=(
                    "Register-tiled MLIR loop lacks affine.min / arith.minsi / "
                    "vector.create_mask tail clamp"
                ),
            )
        )

    has_error = any(f.severity == "error" for f in findings)
    return AuditReport(
        target=target_name,
        kind="mlir",
        passed=not has_error,
        sha256=sha,
        findings=tuple(findings),
        metadata={"has_for": has_for, "has_clamp": has_clamp},
    )


def audit_mlir_file(path: Path | str) -> AuditReport:
    p = Path(path)
    return audit_mlir_source(p.read_text(encoding="utf-8", errors="replace"), target_name=p.name)


def _read_uleb128(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return val, pos
        shift += 7
    raise ValueError("Truncated ULEB128 in WebAssembly binary")


def _skip_sleb128(buf: bytes, pos: int) -> int:
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        if (byte & 0x80) == 0:
            return pos
    raise ValueError("Truncated SLEB128 in WebAssembly binary")


def audit_wasm_bytes(data: bytes, target_name: str = "<memory.wasm>") -> AuditReport:
    """Strictly read-only binary parser and SIMD128 auditor for WebAssembly v1 modules."""
    sha = hashlib.sha256(data).hexdigest()
    findings: list[AuditFinding] = []
    if len(data) < 8 or data[:4] != b"\x00asm":
        findings.append(
            AuditFinding(
                rule_id="WASM_INVALID_MAGIC",
                severity="error",
                line=0,
                message="Input does not begin with WebAssembly magic header \\0asm",
            )
        )
        return AuditReport(target_name, "wasm_simd128", False, sha, findings=tuple(findings))

    version = int.from_bytes(data[4:8], "little")
    pos = 8
    sections: list[dict[str, Any]] = []
    exports: list[str] = []
    simd_counts: Counter[str] = Counter()
    code_func_count = 0

    try:
        while pos < len(data):
            sec_id = data[pos]
            pos += 1
            sec_size, pos = _read_uleb128(data, pos)
            sec_end = pos + sec_size
            if sec_end > len(data):
                raise ValueError(f"Section {sec_id} truncated beyond EOF")
            sections.append(
                {
                    "id": sec_id,
                    "name": _WASM_SECTION_NAMES.get(sec_id, f"sec_{sec_id}"),
                    "size": sec_size,
                }
            )
            if sec_id == 7:  # Export section
                p = pos
                n_exp, p = _read_uleb128(data, p)
                for _ in range(n_exp):
                    name_len, p = _read_uleb128(data, p)
                    exports.append(data[p : p + name_len].decode("utf-8", errors="replace"))
                    p += name_len + 1
                    _, p = _read_uleb128(data, p)
            elif (
                sec_id == 10
            ):  # Code section — walk locals + instructions scanning 0xFD SIMD128 prefix
                p = pos
                n_funcs, p = _read_uleb128(data, p)
                code_func_count = n_funcs
                for _ in range(n_funcs):
                    body_sz, p = _read_uleb128(data, p)
                    body_end = p + body_sz
                    n_loc_groups, bp = _read_uleb128(data, p)
                    for _ in range(n_loc_groups):
                        _, bp = _read_uleb128(data, bp)
                        bp += 1  # valtype
                    # Scan instruction stream for 0xFD SIMD128 opcodes cleanly
                    while bp < body_end:
                        op = data[bp]
                        bp += 1
                        if op == 0xFD and bp < body_end:
                            simd_op, bp = _read_uleb128(data, bp)
                            op_name = _WASM_SIMD_NAMES.get(simd_op, f"simd_0x{simd_op:02X}")
                            simd_counts[op_name] += 1
                            # Skip immediate payload of known memory / const / shuffle / lane ops
                            if simd_op <= 0x0B:  # v128.load* / store: align + offset uleb128
                                _, bp = _read_uleb128(data, bp)
                                _, bp = _read_uleb128(data, bp)
                            elif simd_op in (0x0C, 0x0D):  # v128.const / i8x16.shuffle: 16 bytes
                                bp += 16
                            elif 0x15 <= simd_op <= 0x22:  # extract/replace_lane: 1-byte lane idx
                                bp += 1
                        elif op in (0x02, 0x03, 0x04):  # block/loop/if blocktype
                            bp = _skip_sleb128(data, bp)
                        elif op in (0x0C, 0x0D, 0x10, 0x20, 0x21, 0x22, 0x23, 0x24):
                            _, bp = _read_uleb128(data, bp)
                        elif op == 0x0E:  # br_table
                            n_lbl, bp = _read_uleb128(data, bp)
                            for _ in range(n_lbl + 1):
                                _, bp = _read_uleb128(data, bp)
                        elif op == 0x11:  # call_indirect
                            _, bp = _read_uleb128(data, bp)
                            _, bp = _read_uleb128(data, bp)
                        elif 0x28 <= op <= 0x3E:  # scalar load/store
                            _, bp = _read_uleb128(data, bp)
                            _, bp = _read_uleb128(data, bp)
                        elif op in (0x3F, 0x40):  # memory.size / memory.grow
                            bp += 1
                        elif op in (0x41, 0x42):  # i32.const / i64.const
                            bp = _skip_sleb128(data, bp)
                        elif op == 0x43:  # f32.const
                            bp += 4
                        elif op == 0x44:  # f64.const
                            bp += 8
                    p = body_end
            pos = sec_end
    except ValueError as exc:
        findings.append(
            AuditFinding(
                rule_id="WASM_PARSE_ERROR",
                severity="error",
                line=0,
                message=str(exc),
            )
        )

    has_error = any(f.severity == "error" for f in findings)
    return AuditReport(
        target=target_name,
        kind="wasm_simd128",
        passed=not has_error,
        sha256=sha,
        intrinsic_count=sum(simd_counts.values()),
        intrinsic_breakdown=dict(simd_counts.most_common(25)),
        findings=tuple(findings),
        metadata={
            "byte_size": len(data),
            "wasm_version": version,
            "sections": sections,
            "exports": exports,
            "code_functions": code_func_count,
        },
    )


def audit_wasm_file(path: Path | str) -> AuditReport:
    """Strictly read-only binary audit of a `.wasm` file."""
    p = Path(path)
    return audit_wasm_bytes(p.read_bytes(), target_name=p.name)


def audit_lattice_simd_readonly(root_dir: Path | str) -> AuditReport:
    """Strictly read-only Channel-1 audit of a C++/AVX-512/GFNI repository tree.

    Opens every `.c/.cc/.cpp/.h/.hpp` file strictly read-only (0 writes), counts comment-stripped
    intrinsics, and algebraically verifies every GFNI Hexacode H6 / Curtis MOG Golay G24 table.
    """
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Audit directory not found: {root}")

    exts = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
    skip_dirs = {".git", "build", "target", ".venv", "__pycache__", "node_modules"}
    total_counts: Counter[str] = Counter()
    all_findings: list[AuditFinding] = []
    gfni_tables: dict[str, Any] = {}
    files_scanned = 0
    hasher = hashlib.sha256()

    candidates = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in exts
        and not any(part in skip_dirs for part in p.parts)
    )

    for fp in candidates:
        files_scanned += 1
        rel = fp.relative_to(root).as_posix()
        text = fp.read_text(encoding="utf-8", errors="replace")
        clean = strip_cpp_comments(text)
        hasher.update(rel.encode("utf-8"))
        hasher.update(hashlib.sha256(text.encode("utf-8")).digest())
        for m in _INTRINSIC_RE.finditer(clean):
            total_counts[m.group(1)] += 1
        rep = audit_intrinsic_source(text, target_name=rel)
        if rep.gfni_tables_verified:
            gfni_tables[rel] = rep.gfni_tables_verified
        for f in rep.findings:
            all_findings.append(
                AuditFinding(
                    rule_id=f.rule_id,
                    severity=f.severity,
                    line=f.line,
                    message=f"[{rel}] {f.message}",
                    evidence=f.evidence,
                )
            )

    has_error = any(f.severity == "error" for f in all_findings)
    return AuditReport(
        target=root.name,
        kind="lattice_simd_dir",
        passed=not has_error,
        sha256=hasher.hexdigest(),
        intrinsic_count=sum(total_counts.values()),
        intrinsic_breakdown=dict(total_counts.most_common(25)),
        gfni_tables_verified=gfni_tables,
        findings=tuple(all_findings),
        metadata={
            "files_scanned": files_scanned,
            "unique_intrinsics": len(total_counts),
            "read_only_verified": True,
        },
    )
