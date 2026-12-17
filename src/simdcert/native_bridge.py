"""SIMDCert v1.0.0 — Zero-Overhead ctypes Bridge to `simdcert_avx512.dll`."""

from __future__ import annotations

import array
import ctypes
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SC_FEAT_AVX512F = 1 << 0
SC_FEAT_AVX512BW = 1 << 1
SC_FEAT_AVX512VL = 1 << 2
SC_FEAT_AVX512VBMI = 1 << 3
SC_FEAT_GFNI = 1 << 4
SC_FEAT_VAES = 1 << 5

_CACHED_BRIDGE: NativeBridge | None = None


def _default_dll_path() -> Path:
    env_override = os.environ.get("SIMDCERT_DLL_PATH")
    if env_override:
        return Path(env_override)
    # Package lives at <repo>/src/simdcert/native_bridge.py -> <repo>/artifacts/build/...
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "artifacts" / "build" / "simdcert_avx512.dll"


class NativeBridge:
    """Typed ctypes wrapper around the Zen 5 AVX-512F + GFNI native DLL."""

    def __init__(self, dll_path: Path | str | None = None) -> None:
        path = Path(dll_path) if dll_path is not None else _default_dll_path()
        if not path.is_file():
            raise FileNotFoundError(f"Native DLL not found at {path}")
        self.dll_path = path
        lib = ctypes.CDLL(str(path))
        self._lib = lib
        self._bind_signatures(lib)
        self._features = int(lib.sc_cpuid_features())

    @staticmethod
    def _bind_signatures(lib: Any) -> None:
        lib.sc_cpuid_features.argtypes = []
        lib.sc_cpuid_features.restype = ctypes.c_uint32

        lib.sc_vla_stripmine_reduce_i32_avx512.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.sc_vla_stripmine_reduce_i32_avx512.restype = ctypes.c_int32

        lib.sc_sat_narrow_i32_i16_avx2.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int32,
        ]
        lib.sc_sat_narrow_i32_i16_avx2.restype = ctypes.c_int32

        lib.sc_sat_narrow_i32_i16_avx512.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int32,
        ]
        lib.sc_sat_narrow_i32_i16_avx512.restype = ctypes.c_int32

        lib.sc_gfni_affine_batch_64x.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint8,
        ]
        lib.sc_gfni_affine_batch_64x.restype = ctypes.c_int32

        lib.sc_gfni_aes_sbox_64x.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint8,
        ]
        lib.sc_gfni_aes_sbox_64x.restype = ctypes.c_int32

        lib.sc_gfni_aes128_encrypt_block.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.sc_gfni_aes128_encrypt_block.restype = ctypes.c_int32

        lib.sc_gfni_aes128_encrypt_ecb_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
        ]
        lib.sc_gfni_aes128_encrypt_ecb_batch.restype = ctypes.c_int32

        lib.sc_mlir_clamped_tile_gemm_f32_avx512.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
        ]
        lib.sc_mlir_clamped_tile_gemm_f32_avx512.restype = ctypes.c_int32

        lib.sc_fp32_reassoc_witness.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.sc_fp32_reassoc_witness.restype = ctypes.c_int32

        lib.sc_sha256_canonical.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.sc_sha256_canonical.restype = ctypes.c_int32

    @property
    def cpuid_features(self) -> int:
        return self._features

    def feature_flags(self) -> dict[str, bool]:
        f = self._features
        return {
            "avx512f": bool(f & SC_FEAT_AVX512F),
            "avx512bw": bool(f & SC_FEAT_AVX512BW),
            "avx512vl": bool(f & SC_FEAT_AVX512VL),
            "avx512vbmi": bool(f & SC_FEAT_AVX512VBMI),
            "gfni": bool(f & SC_FEAT_GFNI),
            "vaes": bool(f & SC_FEAT_VAES),
        }

    def vla_stripmine_reduce_i32_array(self, arr: array.array) -> int:
        """Zero-allocation benchmark path accepting a pre-allocated `array('i')`."""
        n = len(arr)
        out = ctypes.c_int64(0)
        if n == 0:
            rc = self._lib.sc_vla_stripmine_reduce_i32_avx512(None, 0, ctypes.byref(out))
        else:
            ptr = (ctypes.c_int32 * n).from_buffer(arr)
            rc = self._lib.sc_vla_stripmine_reduce_i32_avx512(ptr, n, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"sc_vla_stripmine_reduce_i32_avx512 failed: rc={rc}")
        return int(out.value)

    def vla_stripmine_reduce_i32(self, data: Sequence[int]) -> int:
        if isinstance(data, array.array) and data.typecode == "i":
            return self.vla_stripmine_reduce_i32_array(data)
        return self.vla_stripmine_reduce_i32_array(array.array("i", data))

    def sat_narrow_i32_i16_avx2(
        self, a: Sequence[int], b: Sequence[int], apply_fixup: bool = True
    ) -> list[int]:
        if len(a) != 8 or len(b) != 8:
            raise ValueError("AVX2 sat narrow expects 8+8 int32 inputs")
        ca = (ctypes.c_int32 * 8)(*a)
        cb = (ctypes.c_int32 * 8)(*b)
        co = (ctypes.c_int16 * 16)()
        rc = self._lib.sc_sat_narrow_i32_i16_avx2(ca, cb, co, 1 if apply_fixup else 0)
        if rc != 0:
            raise RuntimeError(f"sc_sat_narrow_i32_i16_avx2 failed: rc={rc}")
        return [int(co[i]) for i in range(16)]

    def sat_narrow_i32_i16_avx512(
        self, a: Sequence[int], b: Sequence[int], apply_fixup: bool = True
    ) -> list[int]:
        if len(a) != 16 or len(b) != 16:
            raise ValueError("AVX-512 sat narrow expects 16+16 int32 inputs")
        ca = (ctypes.c_int32 * 16)(*a)
        cb = (ctypes.c_int32 * 16)(*b)
        co = (ctypes.c_int16 * 32)()
        rc = self._lib.sc_sat_narrow_i32_i16_avx512(ca, cb, co, 1 if apply_fixup else 0)
        if rc != 0:
            raise RuntimeError(f"sc_sat_narrow_i32_i16_avx512 failed: rc={rc}")
        return [int(co[i]) for i in range(32)]

    def gfni_affine_batch(self, data: bytes | bytearray, mat_u64: int, imm8: int = 0) -> bytes:
        n = len(data)
        if n == 0:
            return b""
        in_buf = bytearray(data)
        out_buf = bytearray(n)
        pin = (ctypes.c_uint8 * n).from_buffer(in_buf)
        pout = (ctypes.c_uint8 * n).from_buffer(out_buf)
        rc = self._lib.sc_gfni_affine_batch_64x(pin, pout, n, mat_u64, imm8 & 0xFF)
        if rc != 0:
            raise RuntimeError(f"sc_gfni_affine_batch_64x failed: rc={rc}")
        return bytes(out_buf)

    def gfni_affine_into(
        self, in_buf: bytearray, out_buf: bytearray, mat_u64: int, imm8: int = 0
    ) -> None:
        """Zero-allocation benchmark path writing directly into pre-allocated bytearrays."""
        n = len(in_buf)
        pin = (ctypes.c_uint8 * n).from_buffer(in_buf)
        pout = (ctypes.c_uint8 * n).from_buffer(out_buf)
        rc = self._lib.sc_gfni_affine_batch_64x(pin, pout, n, mat_u64, imm8 & 0xFF)
        if rc != 0:
            raise RuntimeError(f"sc_gfni_affine_batch_64x failed: rc={rc}")

    def gfni_aes_sbox_batch(
        self,
        data: bytes | bytearray,
        mat_u64: int = 0xF1E3C78F1F3E7CF8,
        imm8: int = 0x63,
    ) -> bytes:
        n = len(data)
        if n == 0:
            return b""
        in_buf = bytearray(data)
        out_buf = bytearray(n)
        pin = (ctypes.c_uint8 * n).from_buffer(in_buf)
        pout = (ctypes.c_uint8 * n).from_buffer(out_buf)
        rc = self._lib.sc_gfni_aes_sbox_64x(pin, pout, n, mat_u64, imm8 & 0xFF)
        if rc != 0:
            raise RuntimeError(f"sc_gfni_aes_sbox_64x failed: rc={rc}")
        return bytes(out_buf)

    def gfni_aes128_encrypt_block(self, pt: bytes, key: bytes) -> bytes:
        if len(pt) != 16 or len(key) != 16:
            raise ValueError("AES-128 block encrypt requires 16-byte pt and 16-byte key")
        cpt = (ctypes.c_uint8 * 16).from_buffer_copy(pt)
        ckey = (ctypes.c_uint8 * 16).from_buffer_copy(key)
        cct = (ctypes.c_uint8 * 16)()
        rc = self._lib.sc_gfni_aes128_encrypt_block(cpt, ckey, cct)
        if rc != 0:
            raise RuntimeError(f"sc_gfni_aes128_encrypt_block failed: rc={rc}")
        return bytes(cct)

    def gfni_aes128_encrypt_ecb_into(
        self, pt_buf: bytearray, key: bytes, ct_buf: bytearray
    ) -> None:
        if len(pt_buf) % 16 != 0 or len(ct_buf) != len(pt_buf) or len(key) != 16:
            raise ValueError("ECB buffers must be matching multiples of 16 bytes")
        n = len(pt_buf)
        ppt = (ctypes.c_uint8 * n).from_buffer(pt_buf)
        pkey = (ctypes.c_uint8 * 16).from_buffer_copy(key)
        pct = (ctypes.c_uint8 * n).from_buffer(ct_buf)
        rc = self._lib.sc_gfni_aes128_encrypt_ecb_batch(ppt, pkey, pct, n // 16)
        if rc != 0:
            raise RuntimeError(f"sc_gfni_aes128_encrypt_ecb_batch failed: rc={rc}")

    def mlir_clamped_tile_gemm_f32_arrays(
        self,
        arr_a: array.array,
        arr_b: array.array,
        arr_c: array.array,
        m: int,
        n: int,
        k_dim: int,
        lda: int | None = None,
        ldb: int | None = None,
        ldc: int | None = None,
    ) -> None:
        """Zero-allocation benchmark path accepting pre-allocated `array('f')` buffers."""
        lda_r = k_dim if lda is None else lda
        ldb_r = n if ldb is None else ldb
        ldc_r = n if ldc is None else ldc
        if m == 0 or n == 0:
            return
        pa = (ctypes.c_float * len(arr_a)).from_buffer(arr_a) if len(arr_a) > 0 else None
        pb = (ctypes.c_float * len(arr_b)).from_buffer(arr_b) if len(arr_b) > 0 else None
        pc = (ctypes.c_float * len(arr_c)).from_buffer(arr_c)
        rc = self._lib.sc_mlir_clamped_tile_gemm_f32_avx512(
            pa, pb, pc, m, n, k_dim, lda_r, ldb_r, ldc_r
        )
        if rc != 0:
            raise RuntimeError(f"sc_mlir_clamped_tile_gemm_f32_avx512 failed: rc={rc}")

    def mlir_clamped_tile_gemm_f32(
        self,
        a: Sequence[float],
        b: Sequence[float],
        m: int,
        n: int,
        k_dim: int,
        lda: int | None = None,
        ldb: int | None = None,
        ldc: int | None = None,
    ) -> list[float]:
        ldc_r = n if ldc is None else ldc
        if m == 0 or n == 0:
            return []
        arr_a = array.array("f", a)
        arr_b = array.array("f", b)
        arr_c = array.array("f", [0.0] * (m * ldc_r))
        self.mlir_clamped_tile_gemm_f32_arrays(arr_a, arr_b, arr_c, m, n, k_dim, lda, ldb, ldc)
        return list(arr_c)

    def fp32_reassoc_witness(self) -> tuple[float, float]:
        lhs = ctypes.c_float(0.0)
        rhs = ctypes.c_float(0.0)
        rc = self._lib.sc_fp32_reassoc_witness(ctypes.byref(lhs), ctypes.byref(rhs))
        if rc != 0:
            raise RuntimeError(f"sc_fp32_reassoc_witness failed: rc={rc}")
        return float(lhs.value), float(rhs.value)

    def sha256_canonical(self, data: bytes) -> str:
        n = len(data)
        out = (ctypes.c_uint8 * 32)()
        if n == 0:
            rc = self._lib.sc_sha256_canonical(None, 0, out)
        else:
            pin = (ctypes.c_uint8 * n).from_buffer_copy(data)
            rc = self._lib.sc_sha256_canonical(pin, n, out)
        if rc != 0:
            raise RuntimeError(f"sc_sha256_canonical failed: rc={rc}")
        return bytes(out).hex()


def get_native_bridge(dll_path: Path | str | None = None) -> NativeBridge:
    """Return process-cached `NativeBridge` instance (zero reload overhead)."""
    global _CACHED_BRIDGE
    if dll_path is not None:
        return NativeBridge(dll_path)
    if _CACHED_BRIDGE is None:
        _CACHED_BRIDGE = NativeBridge()
    return _CACHED_BRIDGE
