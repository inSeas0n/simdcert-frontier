/*
 * SIMDCert v1.0.0 — Zero-Dependency C++20 / AVX-512F + GFNI + VBMI Native Kernels
 * Target: AMD Ryzen 7 9800X3D (Zen 5) / x86-64 Windows MSVC (/O2 /arch:AVX512 /fp:precise /MT)
 */

#define SIMDCERT_BUILDING_DLL
#include "simdcert_avx512.h"

#if defined(_MSC_VER) || (defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__GFNI__))
#  define SIMDCERT_HAS_AVX512_GFNI 1
#  include <immintrin.h>
#else
#  define SIMDCERT_HAS_AVX512_GFNI 0
#endif
#ifdef _MSC_VER
#  include <intrin.h>
#endif
#include <cstdint>
#include <cstring>

#ifdef _MSC_VER
#  pragma float_control(precise, on, push)
#  pragma fp_contract(off)
#endif

namespace {

static uint32_t detect_cpuid_features() noexcept {
#ifdef _MSC_VER
    int cpu_info[4] = {0, 0, 0, 0};
    __cpuid(cpu_info, 0);
    const int max_leaf = cpu_info[0];
    if (max_leaf < 7) {
        return 0u;
    }

    __cpuid(cpu_info, 1);
    const bool has_osxsave = (cpu_info[2] & (1 << 27)) != 0;
    if (!has_osxsave) {
        return 0u;
    }
    const uint64_t xcr0 = _xgetbv(0);
    /* Require XMM (1), YMM (2), OPMASK (5), ZMM_Hi256 (6), Hi16_ZMM (7) = 0xE6. */
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) {
        return 0u;
    }

    __cpuidex(cpu_info, 7, 0);
    uint32_t flags = 0u;
    if (cpu_info[1] & (1 << 16)) flags |= SC_FEAT_AVX512F;
    if (cpu_info[1] & (1 << 30)) flags |= SC_FEAT_AVX512BW;
    if (cpu_info[1] & (1 << 31)) flags |= SC_FEAT_AVX512VL;
    if (cpu_info[2] & (1 << 1))  flags |= SC_FEAT_AVX512VBMI;
    if (cpu_info[2] & (1 << 8))  flags |= SC_FEAT_GFNI;
    if (cpu_info[2] & (1 << 9))  flags |= SC_FEAT_VAES;
    return flags;
#else
#  if SIMDCERT_HAS_AVX512_GFNI
    return SC_FEAT_AVX512F | SC_FEAT_AVX512BW | SC_FEAT_AVX512VL | SC_FEAT_GFNI;
#  else
    return 0u;
#  endif
#endif
}

static const uint32_t g_cached_features = detect_cpuid_features();

#if SIMDCERT_HAS_AVX512_GFNI
/* Constant-time xtime on 16 bytes in XMM (GF(2^8) / 0x11B). */
static inline __m128i aes_xtime_128(__m128i x) noexcept {
    const __m128i shifted = _mm_add_epi8(x, x);
    const __m128i zero = _mm_setzero_si128();
    const __m128i mask = _mm_cmpgt_epi8(zero, x); /* 0xFF where MSB(x) == 1 */
    return _mm_xor_si128(shifted, _mm_and_si128(mask, _mm_set1_epi8(0x1B)));
}

/* Constant-time AES MixColumns on a 16-byte XMM column-major state. */
static inline __m128i aes_mixcolumns_128(__m128i s) noexcept {
    const __m128i rot1 = _mm_shuffle_epi8(
        s, _mm_setr_epi8(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12));
    const __m128i rot2 = _mm_shuffle_epi8(
        s, _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13));
    const __m128i rot3 = _mm_shuffle_epi8(
        s, _mm_setr_epi8(3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14));
    const __m128i s_xor_r1 = _mm_xor_si128(s, rot1);
    const __m128i xt = aes_xtime_128(s_xor_r1);
    return _mm_xor_si128(xt, _mm_xor_si128(rot1, _mm_xor_si128(rot2, rot3)));
}

/* Constant-time xtime on 64 bytes (4 AES states) in ZMM. */
static inline __m512i aes_xtime_512(__m512i x) noexcept {
    const __m512i shifted = _mm512_add_epi8(x, x);
    const __mmask64 msb = _mm512_movepi8_mask(x);
    const __m512i red = _mm512_maskz_set1_epi8(msb, 0x1B);
    return _mm512_xor_si512(shifted, red);
}

/* Constant-time AES MixColumns on 4 parallel 16-byte AES states in ZMM. */
static inline __m512i aes_mixcolumns_512(__m512i s) noexcept {
    const __m128i r1_128 = _mm_setr_epi8(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
    const __m128i r2_128 = _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m128i r3_128 = _mm_setr_epi8(3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14);
    const __m512i rot1 = _mm512_shuffle_epi8(s, _mm512_broadcast_i32x4(r1_128));
    const __m512i rot2 = _mm512_shuffle_epi8(s, _mm512_broadcast_i32x4(r2_128));
    const __m512i rot3 = _mm512_shuffle_epi8(s, _mm512_broadcast_i32x4(r3_128));
    const __m512i xt = aes_xtime_512(_mm512_xor_si512(s, rot1));
    return _mm512_ternarylogic_epi32(
        xt, rot1, _mm512_xor_si512(rot2, rot3), 0x96);
}

/* Constant-time GFNI AES-128 key expansion (11 x 16-byte round keys, zero lookup tables). */
static void aes128_expand_key_gfni(const uint8_t key[16], __m128i rk[11]) noexcept {
    static constexpr uint8_t kRcon[10] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36
    };
    const __m128i mat = _mm_set1_epi64x(static_cast<long long>(SC_AES_MAT_ZEN5));
    uint8_t cur[16];
    std::memcpy(cur, key, 16);
    rk[0] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur));

    for (int round = 0; round < 10; ++round) {
        /* RotWord(w[3]) then GFNI SubWord. */
        uint8_t tmp[16] = {0};
        tmp[0] = cur[13];
        tmp[1] = cur[14];
        tmp[2] = cur[15];
        tmp[3] = cur[12];
        const __m128i v_in = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp));
        const __m128i v_sub = _mm_gf2p8affineinv_epi64_epi8(v_in, mat, 0x63);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp), v_sub);
        tmp[0] ^= kRcon[round];

        for (int b = 0; b < 4; ++b) cur[b] ^= tmp[b];
        for (int b = 4; b < 16; ++b) cur[b] ^= cur[b - 4];
        rk[round + 1] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur));
    }
}
#else
/* Portable bit-exact C++20 scalar equivalents when compiled without AVX-512F + GFNI. */
static inline int16_t scalar_sat_i32_to_i16(int32_t v) noexcept {
    if (v < -32768) return static_cast<int16_t>(-32768);
    if (v > 32767) return static_cast<int16_t>(32767);
    return static_cast<int16_t>(v);
}

static inline uint8_t scalar_gf256_xtime(uint8_t a) noexcept {
    const uint8_t s = static_cast<uint8_t>(a << 1);
    return (a & 0x80u) ? static_cast<uint8_t>(s ^ 0x1Bu) : s;
}

static inline uint8_t scalar_gf256_mul(uint8_t a, uint8_t b) noexcept {
    uint8_t acc = 0u;
    for (int i = 0; i < 8; ++i) {
        if (b & 1u) acc ^= a;
        a = scalar_gf256_xtime(a);
        b >>= 1;
    }
    return acc;
}

static inline uint8_t scalar_gf256_inv(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    uint8_t acc = 1u;
    uint8_t base = a;
    uint8_t exp = 254u;
    while (exp > 0u) {
        if (exp & 1u) acc = scalar_gf256_mul(acc, base);
        base = scalar_gf256_mul(base, base);
        exp >>= 1;
    }
    return acc;
}

static inline uint8_t scalar_parity8(uint8_t v) noexcept {
    v ^= static_cast<uint8_t>(v >> 4);
    v ^= static_cast<uint8_t>(v >> 2);
    v ^= static_cast<uint8_t>(v >> 1);
    return static_cast<uint8_t>(v & 1u);
}

static inline uint8_t scalar_gf2p8_affine_byte(uint8_t x, uint64_t mat, uint8_t imm8) noexcept {
    uint8_t out = 0u;
    for (int r = 0; r < 8; ++r) {
        const uint8_t row_r = static_cast<uint8_t>((mat >> (8 * r)) & 0xFFu);
        const int bit_pos = 7 - r;
        const uint8_t bit_val = static_cast<uint8_t>(scalar_parity8(static_cast<uint8_t>(x & row_r)) ^ ((imm8 >> bit_pos) & 1u));
        out |= static_cast<uint8_t>(bit_val << bit_pos);
    }
    return out;
}

static inline uint8_t scalar_gf2p8_affineinv_byte(uint8_t x, uint64_t mat, uint8_t imm8) noexcept {
    return scalar_gf2p8_affine_byte(scalar_gf256_inv(x), mat, imm8);
}

static void scalar_aes128_expand_key(const uint8_t key[16], uint8_t rk[11][16]) noexcept {
    static constexpr uint8_t kRcon[10] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36
    };
    uint8_t cur[16];
    std::memcpy(cur, key, 16);
    std::memcpy(rk[0], cur, 16);
    for (int round = 0; round < 10; ++round) {
        uint8_t t[4] = {
            static_cast<uint8_t>(scalar_gf2p8_affineinv_byte(cur[13], SC_AES_MAT_ZEN5, 0x63u) ^ kRcon[round]),
            scalar_gf2p8_affineinv_byte(cur[14], SC_AES_MAT_ZEN5, 0x63u),
            scalar_gf2p8_affineinv_byte(cur[15], SC_AES_MAT_ZEN5, 0x63u),
            scalar_gf2p8_affineinv_byte(cur[12], SC_AES_MAT_ZEN5, 0x63u)
        };
        for (int b = 0; b < 4; ++b) cur[b] ^= t[b];
        for (int b = 4; b < 16; ++b) cur[b] ^= cur[b - 4];
        std::memcpy(rk[round + 1], cur, 16);
    }
}

static void scalar_aes128_encrypt_block(const uint8_t pt[16], const uint8_t rk[11][16], uint8_t ct[16]) noexcept {
    static constexpr int kShiftRows[16] = {
        0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11
    };
    uint8_t st[16];
    for (int i = 0; i < 16; ++i) st[i] = static_cast<uint8_t>(pt[i] ^ rk[0][i]);
    for (int round = 1; round <= 10; ++round) {
        uint8_t sb[16];
        for (int i = 0; i < 16; ++i) sb[i] = scalar_gf2p8_affineinv_byte(st[i], SC_AES_MAT_ZEN5, 0x63u);
        uint8_t sr[16];
        for (int i = 0; i < 16; ++i) sr[i] = sb[kShiftRows[i]];
        if (round < 10) {
            for (int c = 0; c < 4; ++c) {
                const uint8_t s0 = sr[4 * c + 0], s1 = sr[4 * c + 1], s2 = sr[4 * c + 2], s3 = sr[4 * c + 3];
                st[4 * c + 0] = static_cast<uint8_t>(scalar_gf256_xtime(static_cast<uint8_t>(s0 ^ s1)) ^ s1 ^ s2 ^ s3 ^ rk[round][4 * c + 0]);
                st[4 * c + 1] = static_cast<uint8_t>(scalar_gf256_xtime(static_cast<uint8_t>(s1 ^ s2)) ^ s2 ^ s3 ^ s0 ^ rk[round][4 * c + 1]);
                st[4 * c + 2] = static_cast<uint8_t>(scalar_gf256_xtime(static_cast<uint8_t>(s2 ^ s3)) ^ s3 ^ s0 ^ s1 ^ rk[round][4 * c + 2]);
                st[4 * c + 3] = static_cast<uint8_t>(scalar_gf256_xtime(static_cast<uint8_t>(s3 ^ s0)) ^ s0 ^ s1 ^ s2 ^ rk[round][4 * c + 3]);
            }
        } else {
            for (int i = 0; i < 16; ++i) st[i] = static_cast<uint8_t>(sr[i] ^ rk[10][i]);
        }
    }
    std::memcpy(ct, st, 16);
}
#endif

static inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24)
             | (static_cast<uint32_t>(block[4 * i + 1]) << 16)
             | (static_cast<uint32_t>(block[4 * i + 2]) << 8)
             | static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

} /* anonymous namespace */

extern "C" {

SIMDCERT_API uint32_t sc_cpuid_features(void) {
    return g_cached_features;
}

SIMDCERT_API int32_t sc_vla_stripmine_reduce_i32_avx512(
    const int32_t* data, size_t n, int64_t* out_sum) {
    if (out_sum == nullptr || (n > 0 && data == nullptr)) {
        return -1;
    }
#if SIMDCERT_HAS_AVX512_GFNI
    if ((g_cached_features & SC_FEAT_AVX512F) == 0u) {
        return -2;
    }

    __m512i acc_lo = _mm512_setzero_si512();
    __m512i acc_hi = _mm512_setzero_si512();
    size_t idx = 0;
    while (idx < n) {
        const size_t rem = n - idx;
        const size_t step = rem < 16 ? rem : 16;
        const __mmask16 mask = (step == 16)
            ? static_cast<__mmask16>(0xFFFFu)
            : static_cast<__mmask16>((1u << step) - 1u);
        const __m512i v = _mm512_maskz_loadu_epi32(mask, data + idx);
        const __m256i lo = _mm512_castsi512_si256(v);
        const __m256i hi = _mm512_extracti32x8_epi32(v, 1);
        acc_lo = _mm512_add_epi64(acc_lo, _mm512_cvtepi32_epi64(lo));
        acc_hi = _mm512_add_epi64(acc_hi, _mm512_cvtepi32_epi64(hi));
        idx += step;
    }
    const __m512i acc = _mm512_add_epi64(acc_lo, acc_hi);
    *out_sum = static_cast<int64_t>(_mm512_reduce_add_epi64(acc));
#else
    int64_t acc = 0;
    for (size_t idx = 0; idx < n; ++idx) {
        acc += static_cast<int64_t>(data[idx]);
    }
    *out_sum = acc;
#endif
    return 0;
}

SIMDCERT_API int32_t sc_sat_narrow_i32_i16_avx2(
    const int32_t a[8], const int32_t b[8], int16_t out[16], int32_t apply_fixup) {
    if (a == nullptr || b == nullptr || out == nullptr) {
        return -1;
    }
#if SIMDCERT_HAS_AVX512_GFNI
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    __m256i packed = _mm256_packs_epi32(va, vb);
    if (apply_fixup != 0) {
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), packed);
#else
    int16_t raw[16];
    for (int i = 0; i < 4; ++i) {
        raw[0 + i] = scalar_sat_i32_to_i16(a[0 + i]);
        raw[4 + i] = scalar_sat_i32_to_i16(b[0 + i]);
        raw[8 + i] = scalar_sat_i32_to_i16(a[4 + i]);
        raw[12 + i] = scalar_sat_i32_to_i16(b[4 + i]);
    }
    if (apply_fixup == 0) {
        std::memcpy(out, raw, sizeof(raw));
    } else {
        static constexpr int kPerm[4] = {0, 2, 1, 3};
        for (int i = 0; i < 16; ++i) {
            out[i] = raw[4 * kPerm[i / 4] + (i % 4)];
        }
    }
#endif
    return 0;
}

SIMDCERT_API int32_t sc_sat_narrow_i32_i16_avx512(
    const int32_t a[16], const int32_t b[16], int16_t out[32], int32_t apply_fixup) {
    if (a == nullptr || b == nullptr || out == nullptr) {
        return -1;
    }
#if SIMDCERT_HAS_AVX512_GFNI
    if ((g_cached_features & (SC_FEAT_AVX512F | SC_FEAT_AVX512BW)) != (SC_FEAT_AVX512F | SC_FEAT_AVX512BW)) {
        return -2;
    }
    const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a));
    const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b));
    __m512i packed = _mm512_packs_epi32(va, vb);
    if (apply_fixup != 0) {
        const __m512i perm = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
        packed = _mm512_permutexvar_epi64(perm, packed);
    }
    _mm512_storeu_si512(reinterpret_cast<void*>(out), packed);
#else
    int16_t raw[32];
    for (int lane = 0; lane < 4; ++lane) {
        for (int i = 0; i < 4; ++i) {
            raw[8 * lane + i] = scalar_sat_i32_to_i16(a[4 * lane + i]);
            raw[8 * lane + 4 + i] = scalar_sat_i32_to_i16(b[4 * lane + i]);
        }
    }
    if (apply_fixup == 0) {
        std::memcpy(out, raw, sizeof(raw));
    } else {
        static constexpr int kPerm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
        for (int i = 0; i < 32; ++i) {
            out[i] = raw[4 * kPerm[i / 4] + (i % 4)];
        }
    }
#endif
    return 0;
}

SIMDCERT_API int32_t sc_gfni_affine_batch_64x(
    const uint8_t* in_buf, uint8_t* out_buf, size_t n, uint64_t mat, uint8_t imm8) {
    if (n > 0 && (in_buf == nullptr || out_buf == nullptr)) {
        return -1;
    }
#if SIMDCERT_HAS_AVX512_GFNI
    const uint32_t need = SC_FEAT_AVX512F | SC_FEAT_AVX512BW | SC_FEAT_GFNI;
    if ((g_cached_features & need) != need) {
        return -2;
    }
    const __m512i vmat = _mm512_set1_epi64(static_cast<long long>(mat));
    const __m512i vimm = _mm512_set1_epi8(static_cast<char>(imm8));
    size_t idx = 0;
    while (idx < n) {
        const size_t rem = n - idx;
        const size_t step = rem < 64 ? rem : 64;
        const __mmask64 mask = (step == 64)
            ? static_cast<__mmask64>(~0ULL)
            : static_cast<__mmask64>((1ULL << step) - 1ULL);
        const __m512i vx = _mm512_maskz_loadu_epi8(mask, in_buf + idx);
        __m512i vy;
        if (imm8 == 0x63u) {
            vy = _mm512_gf2p8affine_epi64_epi8(vx, vmat, 0x63);
        } else if (imm8 == 0x00u) {
            vy = _mm512_gf2p8affine_epi64_epi8(vx, vmat, 0x00);
        } else {
            /* Lean-proven SC3 identity: gf2p8Affine(x, A, imm8) == gf2p8Affine(x, A, 0) ^ imm8. */
            vy = _mm512_xor_si512(_mm512_gf2p8affine_epi64_epi8(vx, vmat, 0x00), vimm);
        }
        _mm512_mask_storeu_epi8(out_buf + idx, mask, vy);
        idx += step;
    }
#else
    for (size_t idx = 0; idx < n; ++idx) {
        out_buf[idx] = scalar_gf2p8_affine_byte(in_buf[idx], mat, imm8);
    }
#endif
    return 0;
}

SIMDCERT_API int32_t sc_gfni_aes_sbox_64x(
    const uint8_t* in_buf, uint8_t* out_buf, size_t n, uint64_t mat, uint8_t imm8) {
    if (n > 0 && (in_buf == nullptr || out_buf == nullptr)) {
        return -1;
    }
#if SIMDCERT_HAS_AVX512_GFNI
    const uint32_t need = SC_FEAT_AVX512F | SC_FEAT_AVX512BW | SC_FEAT_GFNI;
    if ((g_cached_features & need) != need) {
        return -2;
    }
    const __m512i vmat = _mm512_set1_epi64(static_cast<long long>(mat));
    const __m512i vimm = _mm512_set1_epi8(static_cast<char>(imm8));
    size_t idx = 0;
    while (idx < n) {
        const size_t rem = n - idx;
        const size_t step = rem < 64 ? rem : 64;
        const __mmask64 mask = (step == 64)
            ? static_cast<__mmask64>(~0ULL)
            : static_cast<__mmask64>((1ULL << step) - 1ULL);
        const __m512i vx = _mm512_maskz_loadu_epi8(mask, in_buf + idx);
        __m512i vy;
        if (imm8 == 0x63u) {
            vy = _mm512_gf2p8affineinv_epi64_epi8(vx, vmat, 0x63);
        } else if (imm8 == 0x00u) {
            vy = _mm512_gf2p8affineinv_epi64_epi8(vx, vmat, 0x00);
        } else {
            vy = _mm512_xor_si512(_mm512_gf2p8affineinv_epi64_epi8(vx, vmat, 0x00), vimm);
        }
        _mm512_mask_storeu_epi8(out_buf + idx, mask, vy);
        idx += step;
    }
#else
    for (size_t idx = 0; idx < n; ++idx) {
        out_buf[idx] = scalar_gf2p8_affineinv_byte(in_buf[idx], mat, imm8);
    }
#endif
    return 0;
}

SIMDCERT_API int32_t sc_gfni_aes128_encrypt_block(
    const uint8_t pt[16], const uint8_t key[16], uint8_t ct[16]) {
    if (pt == nullptr || key == nullptr || ct == nullptr) {
        return -1;
    }
#if SIMDCERT_HAS_AVX512_GFNI
    const uint32_t need = SC_FEAT_AVX512VL | SC_FEAT_GFNI;
    if ((g_cached_features & need) != need) {
        return -2;
    }
    __m128i rk[11];
    aes128_expand_key_gfni(key, rk);

    const __m128i mat = _mm_set1_epi64x(static_cast<long long>(SC_AES_MAT_ZEN5));
    const __m128i sr = _mm_setr_epi8(
        0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11);

    __m128i state = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(pt)), rk[0]);
    for (int round = 1; round <= 9; ++round) {
        state = _mm_gf2p8affineinv_epi64_epi8(state, mat, 0x63);
        state = _mm_shuffle_epi8(state, sr);
        state = aes_mixcolumns_128(state);
        state = _mm_xor_si128(state, rk[round]);
    }
    state = _mm_gf2p8affineinv_epi64_epi8(state, mat, 0x63);
    state = _mm_shuffle_epi8(state, sr);
    state = _mm_xor_si128(state, rk[10]);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(ct), state);
#else
    uint8_t rk[11][16];
    scalar_aes128_expand_key(key, rk);
    scalar_aes128_encrypt_block(pt, rk, ct);
#endif
    return 0;
}

SIMDCERT_API int32_t sc_gfni_aes128_encrypt_ecb_batch(
    const uint8_t* pt, const uint8_t key[16], uint8_t* ct, size_t n_blocks) {
    if (key == nullptr || (n_blocks > 0 && (pt == nullptr || ct == nullptr))) {
        return -1;
    }
#if SIMDCERT_HAS_AVX512_GFNI
    const uint32_t need = SC_FEAT_AVX512F | SC_FEAT_AVX512BW | SC_FEAT_AVX512VL | SC_FEAT_GFNI;
    if ((g_cached_features & need) != need) {
        return -2;
    }
    __m128i rk128[11];
    aes128_expand_key_gfni(key, rk128);
    __m512i rk512[11];
    for (int r = 0; r < 11; ++r) {
        rk512[r] = _mm512_broadcast_i32x4(rk128[r]);
    }
    const __m512i mat512 = _mm512_set1_epi64(static_cast<long long>(SC_AES_MAT_ZEN5));
    const __m128i sr128 = _mm_setr_epi8(
        0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11);
    const __m512i sr512 = _mm512_broadcast_i32x4(sr128);

    size_t b = 0;
    for (; b + 4 <= n_blocks; b += 4) {
        __m512i st = _mm512_xor_si512(
            _mm512_loadu_si512(reinterpret_cast<const void*>(pt + 16 * b)), rk512[0]);
        for (int round = 1; round <= 9; ++round) {
            st = _mm512_gf2p8affineinv_epi64_epi8(st, mat512, 0x63);
            st = _mm512_shuffle_epi8(st, sr512);
            st = aes_mixcolumns_512(st);
            st = _mm512_xor_si512(st, rk512[round]);
        }
        st = _mm512_gf2p8affineinv_epi64_epi8(st, mat512, 0x63);
        st = _mm512_shuffle_epi8(st, sr512);
        st = _mm512_xor_si512(st, rk512[10]);
        _mm512_storeu_si512(reinterpret_cast<void*>(ct + 16 * b), st);
    }
    for (; b < n_blocks; ++b) {
        const __m128i mat = _mm_set1_epi64x(static_cast<long long>(SC_AES_MAT_ZEN5));
        __m128i st = _mm_xor_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(pt + 16 * b)), rk128[0]);
        for (int round = 1; round <= 9; ++round) {
            st = _mm_gf2p8affineinv_epi64_epi8(st, mat, 0x63);
            st = _mm_shuffle_epi8(st, sr128);
            st = aes_mixcolumns_128(st);
            st = _mm_xor_si128(st, rk128[round]);
        }
        st = _mm_gf2p8affineinv_epi64_epi8(st, mat, 0x63);
        st = _mm_shuffle_epi8(st, sr128);
        st = _mm_xor_si128(st, rk128[10]);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ct + 16 * b), st);
    }
#else
    uint8_t rk[11][16];
    scalar_aes128_expand_key(key, rk);
    for (size_t b = 0; b < n_blocks; ++b) {
        scalar_aes128_encrypt_block(pt + 16 * b, rk, ct + 16 * b);
    }
#endif
    return 0;
}

SIMDCERT_API int32_t sc_mlir_clamped_tile_gemm_f32_avx512(
    const float* A, const float* B, float* C,
    int64_t M, int64_t N, int64_t K,
    int64_t lda, int64_t ldb, int64_t ldc) {
    if (M < 0 || N < 0 || K < 0 || lda < K || ldb < N || ldc < N) {
        return -1;
    }
    if ((M > 0 && N > 0) && (C == nullptr || (K > 0 && (A == nullptr || B == nullptr)))) {
        return -1;
    }
    /* Explicit SC4 int64 overflow guard (M, N, K, strides <= 2^30). */
    constexpr int64_t kMaxDim = 1LL << 30;
    if (M > kMaxDim || N > kMaxDim || K > kMaxDim || lda > kMaxDim || ldb > kMaxDim || ldc > kMaxDim) {
        return -3;
    }
#if SIMDCERT_HAS_AVX512_GFNI
    if ((g_cached_features & SC_FEAT_AVX512F) == 0u) {
        return -2;
    }
#endif
    if (M == 0 || N == 0) {
        return 0;
    }

#if SIMDCERT_HAS_AVX512_GFNI
    constexpr int64_t TM = 4;
    constexpr int64_t TN = 16;

    for (int64_t i0 = 0; i0 < M; i0 += TM) {
        const int64_t m_tile = (M - i0 < TM) ? (M - i0) : TM;
        for (int64_t j0 = 0; j0 < N; j0 += TN) {
            const int64_t n_tile = (N - j0 < TN) ? (N - j0) : TN;
            const __mmask16 mask = (n_tile == 16)
                ? static_cast<__mmask16>(0xFFFFu)
                : static_cast<__mmask16>((1u << n_tile) - 1u);

            __m512 acc[TM];
            for (int64_t ti = 0; ti < m_tile; ++ti) {
                acc[ti] = _mm512_setzero_ps();
            }
            for (int64_t k = 0; k < K; ++k) {
                const __m512 vb = _mm512_maskz_loadu_ps(mask, B + k * ldb + j0);
                for (int64_t ti = 0; ti < m_tile; ++ti) {
                    const __m512 va = _mm512_set1_ps(A[(i0 + ti) * lda + k]);
                    /* Zero-FMA strictly order-preserving multiply-then-add (SC4b). */
                    const __m512 prod = _mm512_mul_ps(va, vb);
                    acc[ti] = _mm512_add_ps(acc[ti], prod);
                }
            }
            for (int64_t ti = 0; ti < m_tile; ++ti) {
                _mm512_mask_storeu_ps(C + (i0 + ti) * ldc + j0, mask, acc[ti]);
            }
        }
    }
#else
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                const float prod = A[i * lda + k] * B[k * ldb + j];
                acc = acc + prod;
            }
            C[i * ldc + j] = acc;
        }
    }
#endif
    return 0;
}

SIMDCERT_API int32_t sc_fp32_reassoc_witness(float* out_lhs, float* out_rhs) {
    if (out_lhs == nullptr || out_rhs == nullptr) {
        return -1;
    }
    volatile float a = 16777216.0f; /* 2^24 */
    volatile float b = 1.0f;
    volatile float c = 1.0f;
    const float ab = a + b;
    const float bc = b + c;
    *out_lhs = ab + c; /* (2^24 + 1) + 1 = 2^24 */
    *out_rhs = a + bc; /* 2^24 + (1 + 1) = 2^24 + 2 */
    return 0;
}

SIMDCERT_API int32_t sc_sha256_canonical(
    const uint8_t* data, size_t len, uint8_t out32[32]) {
    if (out32 == nullptr || (len > 0 && data == nullptr)) {
        return -1;
    }
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t offset = 0;
    while (offset + 64 <= len) {
        sha256_transform(state, data + offset);
        offset += 64;
    }
    uint8_t tail[128] = {0};
    const size_t rem = len - offset;
    if (rem > 0) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 8 + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    sha256_transform(state, tail);
    if (pad_len == 128u) {
        sha256_transform(state, tail + 64);
    }
    for (int i = 0; i < 8; ++i) {
        out32[4 * i]     = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
        out32[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
        out32[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
        out32[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
    return 0;
}

} /* extern "C" */

#ifdef _MSC_VER
#  pragma float_control(pop)
#endif
