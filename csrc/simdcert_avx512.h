#ifndef SIMDCERT_AVX512_H
#define SIMDCERT_AVX512_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef SIMDCERT_BUILDING_DLL
#    define SIMDCERT_API __declspec(dllexport)
#  else
#    define SIMDCERT_API __declspec(dllimport)
#  endif
#else
#  define SIMDCERT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* CPUID feature bitmask returned by sc_cpuid_features(). */
#define SC_FEAT_AVX512F    (1u << 0)
#define SC_FEAT_AVX512BW   (1u << 1)
#define SC_FEAT_AVX512VL   (1u << 2)
#define SC_FEAT_AVX512VBMI (1u << 3)
#define SC_FEAT_GFNI       (1u << 4)
#define SC_FEAT_VAES       (1u << 5)

/* Canonical Zen 5 GFNI AES affine matrix (MSB-row-first) and imm8. */
#define SC_AES_MAT_ZEN5    0xF1E3C78F1F3E7CF8ULL
#define SC_AES_IMM8        0x63u

SIMDCERT_API uint32_t sc_cpuid_features(void);

/* SC1: Masked VLA strip-mine int32 -> int64 reduction using _mm512_maskz_loadu_epi32. */
SIMDCERT_API int32_t sc_vla_stripmine_reduce_i32_avx512(
    const int32_t* data, size_t n, int64_t* out_sum);

/* SC2 (AVX2 16-lane): _mm256_packs_epi32 + optional _mm256_permute4x64_epi64(0xD8). */
SIMDCERT_API int32_t sc_sat_narrow_i32_i16_avx2(
    const int32_t a[8], const int32_t b[8], int16_t out[16], int32_t apply_fixup);

/* SC2 (AVX-512 32-lane): _mm512_packs_epi32 + optional _mm512_permutexvar_epi64([0,2,4,6,1,3,5,7]). */
SIMDCERT_API int32_t sc_sat_narrow_i32_i16_avx512(
    const int32_t a[16], const int32_t b[16], int16_t out[32], int32_t apply_fixup);

/* SC3: Real hardware _mm512_gf2p8affine_epi64_epi8 (64 bytes/iter + masked tail). */
SIMDCERT_API int32_t sc_gfni_affine_batch_64x(
    const uint8_t* in_buf, uint8_t* out_buf, size_t n, uint64_t mat, uint8_t imm8);

/* SC3: Real hardware _mm512_gf2p8affineinv_epi64_epi8 (64 bytes/iter + masked tail). */
SIMDCERT_API int32_t sc_gfni_aes_sbox_64x(
    const uint8_t* in_buf, uint8_t* out_buf, size_t n, uint64_t mat, uint8_t imm8);

/* SC3 + SC5: Constant-time FIPS-197 AES-128 block encrypt via hardware GFNI SubBytes. */
SIMDCERT_API int32_t sc_gfni_aes128_encrypt_block(
    const uint8_t pt[16], const uint8_t key[16], uint8_t ct[16]);

/* SC3 + SC5: Constant-time 4-block-parallel ZMM AVX-512F+GFNI AES-128 ECB batch. */
SIMDCERT_API int32_t sc_gfni_aes128_encrypt_ecb_batch(
    const uint8_t* pt, const uint8_t key[16], uint8_t* ct, size_t n_blocks);

/* SC4: Clamped MLIR register-tiled FP32 GEMM (TM=4, TN=16) with int64 strides & zero-FMA order. */
SIMDCERT_API int32_t sc_mlir_clamped_tile_gemm_f32_avx512(
    const float* A, const float* B, float* C,
    int64_t M, int64_t N, int64_t K,
    int64_t lda, int64_t ldb, int64_t ldc);

/* SC4 / BUG4b: Hardware IEEE-754 FP32 reassociation witness at 2^24. */
SIMDCERT_API int32_t sc_fp32_reassoc_witness(float* out_lhs, float* out_rhs);

/* Canonical FIPS-180-4 SHA-256 (zero external dependencies). */
SIMDCERT_API int32_t sc_sha256_canonical(
    const uint8_t* data, size_t len, uint8_t out32[32]);

#ifdef __cplusplus
}
#endif

#endif /* SIMDCERT_AVX512_H */
