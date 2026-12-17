"""SIMDCert v1.0.0 — Parametric Vector IR (`ParamVecIR`) and MIR AST definitions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class TailPolicy(StrEnum):
    """VLA tail policy semantics (SC1)."""

    MASKZ = "maskz"
    TAIL_UNDISTURBED = "tail_undisturbed"
    TAIL_AGNOSTIC = "tail_agnostic"
    UNMASKED = "unmasked"


class SecLevel(StrEnum):
    """Two-point information-flow security lattice (SC5)."""

    PUBLIC = "public"
    SECRET = "secret"

    def lub(self, other: SecLevel) -> SecLevel:
        """Least upper bound in the 2-point security lattice."""
        if self is SecLevel.SECRET or other is SecLevel.SECRET:
            return SecLevel.SECRET
        return SecLevel.PUBLIC


class ISATarget(StrEnum):
    """Supported SIMD ISA backends."""

    SCALAR = "scalar"
    ARM_NEON = "arm_neon"
    ARM_SVE = "arm_sve"
    RISCV_RVV = "riscv_rvv"
    X86_AVX2 = "x86_avx2"
    X86_AVX512_GFNI = "x86_avx512_gfni"
    WASM_SIMD128 = "wasm_simd128"


class NarrowMode(StrEnum):
    """Integer narrowing mode (SC2)."""

    SATURATING_SIGNED = "saturating_signed"
    WRAPPING = "wrapping"


class FPMode(StrEnum):
    """IEEE-754 floating-point reassociation and rounding discipline (SC4b)."""

    STRICT_ORDER = "strict_order"
    EXACT_INTEGER_2_24 = "exact_integer_2_24"
    FAST_MATH_REASSOC = "fast_math_reassoc"


@dataclass(frozen=True)
class StripMineSpec:
    """Parametric VLA strip-mine loop specification (`VL >= 1`, SC1)."""

    n_elems: int
    vl_max: int
    tail_policy: TailPolicy = TailPolicy.MASKZ
    elem_bits: int = 32
    signed: bool = True

    def validate(self) -> None:
        if self.vl_max < 1:
            raise ValueError(f"vl_max must be >= 1, got {self.vl_max}")
        if self.n_elems < 0:
            raise ValueError(f"n_elems must be >= 0, got {self.n_elems}")
        if self.elem_bits not in (8, 16, 32, 64):
            raise ValueError(f"Unsupported elem_bits: {self.elem_bits}")


@dataclass(frozen=True)
class LanePermSpec:
    """Cross-ISA narrowing + permutation fixup specification (SC2)."""

    src_isa: ISATarget
    dst_isa: ISATarget
    lanes: int
    narrow_mode: NarrowMode = NarrowMode.SATURATING_SIGNED
    chunk_perm: tuple[int, ...] = (0, 2, 1, 3)

    def validate(self) -> None:
        if self.lanes not in (16, 32):
            raise ValueError(f"Expected 16 (AVX2) or 32 (AVX-512) lanes, got {self.lanes}")
        chunks = self.lanes // 4
        if len(self.chunk_perm) != chunks or sorted(self.chunk_perm) != list(range(chunks)):
            raise ValueError(f"Invalid chunk permutation {self.chunk_perm} for {chunks} chunks")


@dataclass(frozen=True)
class GFNISpec:
    """Zen 5 GFNI 8x8 GF(2) affine / inverse-affine specification (SC3)."""

    matrix_u64: int
    imm8: int = 0x00
    invert_in_gf256: bool = False
    name: str = "gfni_affine"

    def validate(self) -> None:
        if not (0 <= self.matrix_u64 < (1 << 64)):
            raise ValueError("matrix_u64 out of uint64 range")
        if not (0 <= self.imm8 < 256):
            raise ValueError("imm8 out of uint8 range")


@dataclass(frozen=True)
class TileSpec:
    """MLIR CPU register-tiled loop nest specification (SC4)."""

    m_dim: int
    n_dim: int
    k_dim: int
    tile_m: int
    tile_n: int
    tile_k: int = 1
    lda: int | None = None
    ldb: int | None = None
    ldc: int | None = None
    clamped: bool = True
    index_bits: int = 64
    fp_mode: FPMode = FPMode.STRICT_ORDER

    def resolved_strides(self) -> tuple[int, int, int]:
        return (
            self.lda if self.lda is not None else self.k_dim,
            self.ldb if self.ldb is not None else self.n_dim,
            self.ldc if self.ldc is not None else self.n_dim,
        )

    def validate(self) -> None:
        if self.m_dim < 0 or self.n_dim < 0 or self.k_dim < 0:
            raise ValueError("Matrix dimensions must be non-negative")
        if self.tile_m < 1 or self.tile_n < 1 or self.tile_k < 1:
            raise ValueError("Tile sizes must be >= 1")
        if self.index_bits not in (32, 64):
            raise ValueError("index_bits must be 32 or 64")


@dataclass(frozen=True)
class MOp:
    """Minimal MIR instruction node for constant-time & semantic auditing (SC5)."""

    opcode: str
    addr_level: SecLevel = SecLevel.PUBLIC
    branch_level: SecLevel = SecLevel.PUBLIC
    data_level: SecLevel = SecLevel.PUBLIC
    imm: int = 0
    note: str = ""


@dataclass(frozen=True)
class KernelSpec:
    """Complete `ParamVecIR` kernel certificate target."""

    kernel_id: str
    kind: str  # "stripmine" | "narrow_perm" | "gfni" | "mlir_tile" | "aes128_ct"
    src_isa: ISATarget
    dst_isa: ISATarget
    stripmine: StripMineSpec | None = None
    lane_perm: LanePermSpec | None = None
    gfni: GFNISpec | None = None
    tile: TileSpec | None = None
    mir_ops: tuple[MOp, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_canonical_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        # Normalize Enum / tuple values to JSON primitives deterministically
        return json.loads(json.dumps(raw, sort_keys=True))

    def canonical_json(self) -> str:
        return json.dumps(
            self.to_canonical_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def digest_sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def canonical_sha256(obj: Any) -> str:
    """Deterministic SHA-256 over canonical sorted compact ASCII JSON."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
