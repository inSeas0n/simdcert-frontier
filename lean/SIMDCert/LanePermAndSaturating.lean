/-
SIMDCert — Module 3: LanePermAndSaturating (SC2 + BUG2)
Exact signed Int32 -> Int16 saturating narrowing, permutation group invertibility,
AVX2 `_mm256_packs_epi32 + vpermq 0xD8 == Neon vqmovn` (16 lanes),
AVX-512 `_mm512_packs_epi32 + permutexvar_epi64 == Neon vqmovn` (32 lanes),
and constructive BUG2 / wrapping-narrow refutations.
Pure Init Lean 4.37.0 (zero Mathlib, zero Classical.choice).
-/
import SIMDCert.ParamVecIR

namespace SIMDCert

/-- Exact signed `Int32 -> Int16` saturating narrowing `clamp(x, -32768, 32767)`. -/
def satNarrowI32ToI16 (x : Int) : Int :=
  if x < -32768 then -32768
  else if 32767 < x then 32767
  else x

/-- Unsigned/signed wrapping truncation to `int16` (models wrapping-narrow bug). -/
def wrapNarrowI32ToI16 (x : Int) : Int :=
  let m := x % 65536
  if m ≥ 32768 then m - 65536 else m

/-- Bijective lane permutation of `n` chunks with explicit inverse proofs. -/
structure LanePerm (n : Nat) where
  fwd : Fin n → Fin n
  inv : Fin n → Fin n
  left_inv : ∀ i : Fin n, inv (fwd i) = i
  right_inv : ∀ i : Fin n, fwd (inv i) = i

/-- 4-chunk permutation `vpermq 0xD8` = `[0, 2, 1, 3]` (involution on `Fin 4`). -/
def perm0xD8Fn (i : Fin 4) : Fin 4 :=
  match i.val with
  | 0 => ⟨0, by decide⟩
  | 1 => ⟨2, by decide⟩
  | 2 => ⟨1, by decide⟩
  | _ => ⟨3, by decide⟩

/-- 8-chunk AVX-512 ZMM fixup permutation `[0, 2, 4, 6, 1, 3, 5, 7]` (restores contiguous Neon order). -/
def permZmmUnshuffleFn (i : Fin 8) : Fin 8 :=
  match i.val with
  | 0 => ⟨0, by decide⟩
  | 1 => ⟨2, by decide⟩
  | 2 => ⟨4, by decide⟩
  | 3 => ⟨6, by decide⟩
  | 4 => ⟨1, by decide⟩
  | 5 => ⟨3, by decide⟩
  | 6 => ⟨5, by decide⟩
  | _ => ⟨7, by decide⟩

/-- Inverse of `permZmmUnshuffleFn`: `[0, 4, 1, 5, 2, 6, 3, 7]`. -/
def permZmmInterleaveFn (i : Fin 8) : Fin 8 :=
  match i.val with
  | 0 => ⟨0, by decide⟩
  | 1 => ⟨4, by decide⟩
  | 2 => ⟨1, by decide⟩
  | 3 => ⟨5, by decide⟩
  | 4 => ⟨2, by decide⟩
  | 5 => ⟨6, by decide⟩
  | 6 => ⟨3, by decide⟩
  | _ => ⟨7, by decide⟩

/-- `vpermq 0xD8` is a self-inverse permutation on 4 × 64-bit chunks. -/
theorem perm0xD8_involution : ∀ i : Fin 4, perm0xD8Fn (perm0xD8Fn i) = i := by
  intro ⟨v, hv⟩
  match v, hv with
  | 0, _ => rfl
  | 1, _ => rfl
  | 2, _ => rfl
  | 3, _ => rfl

/-- `permZmmInterleaveFn` is the left inverse of `permZmmUnshuffleFn`. -/
theorem permZmm_left_inv : ∀ i : Fin 8, permZmmInterleaveFn (permZmmUnshuffleFn i) = i := by
  intro ⟨v, hv⟩
  match v, hv with
  | 0, _ => rfl
  | 1, _ => rfl
  | 2, _ => rfl
  | 3, _ => rfl
  | 4, _ => rfl
  | 5, _ => rfl
  | 6, _ => rfl
  | 7, _ => rfl

/-- `permZmmInterleaveFn` is the right inverse of `permZmmUnshuffleFn`. -/
theorem permZmm_right_inv : ∀ i : Fin 8, permZmmUnshuffleFn (permZmmInterleaveFn i) = i := by
  intro ⟨v, hv⟩
  match v, hv with
  | 0, _ => rfl
  | 1, _ => rfl
  | 2, _ => rfl
  | 3, _ => rfl
  | 4, _ => rfl
  | 5, _ => rfl
  | 6, _ => rfl
  | 7, _ => rfl

/-- Packaged `LanePerm 4` witness for `vpermq 0xD8`. -/
def lanePerm0xD8 : LanePerm 4 :=
  { fwd := perm0xD8Fn
    inv := perm0xD8Fn
    left_inv := perm0xD8_involution
    right_inv := perm0xD8_involution }

/-- Packaged `LanePerm 8` witness for AVX-512 `vpermq` ZMM unshuffle. -/
def lanePermZmmFixup : LanePerm 8 :=
  { fwd := permZmmUnshuffleFn
    inv := permZmmInterleaveFn
    left_inv := permZmm_left_inv
    right_inv := permZmm_right_inv }

/-- Constructive 1-step peel on `Fin (n + 1)` without `_sparseCasesOn` (`0 Classical.choice`). -/
private theorem fin_peel {n : Nat} {P : Fin (n + 1) → Prop}
    (h0 : P ⟨0, Nat.zero_lt_succ n⟩)
    (hs : ∀ k : Fin n, P ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩) :
    ∀ i : Fin (n + 1), P i := by
  intro ⟨v, hv⟩
  cases v with
  | zero => exact h0
  | succ k => exact hs ⟨k, Nat.lt_of_succ_lt_succ hv⟩

/-- Helper for finite case exhaustion on `Fin 16` without `_sparseCasesOn` or `omega`. -/
private theorem fin16_cases (P : Fin 16 → Prop)
    (h0 : P ⟨0, by decide⟩) (h1 : P ⟨1, by decide⟩) (h2 : P ⟨2, by decide⟩) (h3 : P ⟨3, by decide⟩)
    (h4 : P ⟨4, by decide⟩) (h5 : P ⟨5, by decide⟩) (h6 : P ⟨6, by decide⟩) (h7 : P ⟨7, by decide⟩)
    (h8 : P ⟨8, by decide⟩) (h9 : P ⟨9, by decide⟩) (h10 : P ⟨10, by decide⟩) (h11 : P ⟨11, by decide⟩)
    (h12 : P ⟨12, by decide⟩) (h13 : P ⟨13, by decide⟩) (h14 : P ⟨14, by decide⟩) (h15 : P ⟨15, by decide⟩) :
    ∀ i : Fin 16, P i :=
  fin_peel h0 (fin_peel h1 (fin_peel h2 (fin_peel h3
    (fin_peel h4 (fin_peel h5 (fin_peel h6 (fin_peel h7
      (fin_peel h8 (fin_peel h9 (fin_peel h10 (fin_peel h11
        (fin_peel h12 (fin_peel h13 (fin_peel h14 (fin_peel h15
          (fun ⟨_, hk⟩ => absurd hk (Nat.not_lt_zero _)))))))))))))))))

/-- Helper for finite case exhaustion on `Fin 32` without `_sparseCasesOn` or `omega`. -/
private theorem fin32_cases (P : Fin 32 → Prop)
    (h0 : P ⟨0, by decide⟩) (h1 : P ⟨1, by decide⟩) (h2 : P ⟨2, by decide⟩) (h3 : P ⟨3, by decide⟩)
    (h4 : P ⟨4, by decide⟩) (h5 : P ⟨5, by decide⟩) (h6 : P ⟨6, by decide⟩) (h7 : P ⟨7, by decide⟩)
    (h8 : P ⟨8, by decide⟩) (h9 : P ⟨9, by decide⟩) (h10 : P ⟨10, by decide⟩) (h11 : P ⟨11, by decide⟩)
    (h12 : P ⟨12, by decide⟩) (h13 : P ⟨13, by decide⟩) (h14 : P ⟨14, by decide⟩) (h15 : P ⟨15, by decide⟩)
    (h16 : P ⟨16, by decide⟩) (h17 : P ⟨17, by decide⟩) (h18 : P ⟨18, by decide⟩) (h19 : P ⟨19, by decide⟩)
    (h20 : P ⟨20, by decide⟩) (h21 : P ⟨21, by decide⟩) (h22 : P ⟨22, by decide⟩) (h23 : P ⟨23, by decide⟩)
    (h24 : P ⟨24, by decide⟩) (h25 : P ⟨25, by decide⟩) (h26 : P ⟨26, by decide⟩) (h27 : P ⟨27, by decide⟩)
    (h28 : P ⟨28, by decide⟩) (h29 : P ⟨29, by decide⟩) (h30 : P ⟨30, by decide⟩) (h31 : P ⟨31, by decide⟩) :
    ∀ i : Fin 32, P i :=
  fin_peel h0 (fin_peel h1 (fin_peel h2 (fin_peel h3
    (fin_peel h4 (fin_peel h5 (fin_peel h6 (fin_peel h7
      (fin_peel h8 (fin_peel h9 (fin_peel h10 (fin_peel h11
        (fin_peel h12 (fin_peel h13 (fin_peel h14 (fin_peel h15
          (fin_peel h16 (fin_peel h17 (fin_peel h18 (fin_peel h19
            (fin_peel h20 (fin_peel h21 (fin_peel h22 (fin_peel h23
              (fin_peel h24 (fin_peel h25 (fin_peel h26 (fin_peel h27
                (fin_peel h28 (fin_peel h29 (fin_peel h30 (fin_peel h31
                  (fun ⟨_, hk⟩ => absurd hk (Nat.not_lt_zero _)))))))))))))))))))))))))))))))))

/-- Constructive index helper: `i : Fin 16` implies `i.val / 4 < 4` (`0 Classical.choice`). -/
private theorem div4_lt4 (i : Fin 16) : i.val / 4 < 4 :=
  fin16_cases (fun x => x.val / 4 < 4)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) i

/-- Constructive index helper: `i : Fin 32` implies `i.val / 4 < 8` (`0 Classical.choice`). -/
private theorem div4_lt8 (i : Fin 32) : i.val / 4 < 8 :=
  fin32_cases (fun x => x.val / 4 < 8)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) i

/-- Constructive index helper: `c < 4` implies `4 * c + i % 4 < 16`. -/
private theorem chunk4_off_lt16 {c i : Nat} (hc : c < 4) : 4 * c + i % 4 < 16 := by
  have hmod : i % 4 < 4 := Nat.mod_lt i (by decide)
  have h1 : 4 * c + i % 4 < 4 * c + 4 := Nat.add_lt_add_left hmod (4 * c)
  have h2 : 4 * c + 4 = 4 * (c + 1) := by rw [Nat.mul_succ]
  have h3 : 4 * (c + 1) ≤ 4 * 4 := Nat.mul_le_mul_left 4 hc
  exact Nat.lt_of_lt_of_le (h2 ▸ h1) h3

/-- Constructive index helper: `c < 8` implies `4 * c + i % 4 < 32`. -/
private theorem chunk8_off_lt32 {c i : Nat} (hc : c < 8) : 4 * c + i % 4 < 32 := by
  have hmod : i % 4 < 4 := Nat.mod_lt i (by decide)
  have h1 : 4 * c + i % 4 < 4 * c + 4 := Nat.add_lt_add_left hmod (4 * c)
  have h2 : 4 * c + 4 = 4 * (c + 1) := by rw [Nat.mul_succ]
  have h3 : 4 * (c + 1) ≤ 4 * 8 := Nat.mul_le_mul_left 4 hc
  exact Nat.lt_of_lt_of_le (h2 ▸ h1) h3

/-- Constructive index helper: `i : Fin 32` implies `4 * (i.val / 8) + i.val % 4 < 16` (`0 Classical.choice`). -/
private theorem lane128_off_lt16 (i : Fin 32) : 4 * (i.val / 8) + i.val % 4 < 16 :=
  fin32_cases (fun x => 4 * (x.val / 8) + x.val % 4 < 16)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) i

/-- Contiguous Arm Neon `vqmovn_s32(a) || vqmovn_s32(b)` over 16 lanes (`8 + 8`). -/
def neonVqmovn16 (a b : Fin 8 → Int) (i : Fin 16) : Int :=
  if h : i.val < 8 then
    satNarrowI32ToI16 (a ⟨i.val, h⟩)
  else
    satNarrowI32ToI16 (b ⟨i.val - 8, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt h) i.isLt⟩)

/-- Raw AVX2 128-bit in-lane `_mm256_packs_epi32(a, b)` over 16 lanes.
    Lane 0..3 = sat(a[0..3]), Lane 4..7 = sat(b[0..3]),
    Lane 8..11 = sat(a[4..7]), Lane 12..15 = sat(b[4..7]). -/
def avx2PacksEpi32 (a b : Fin 8 → Int) (i : Fin 16) : Int :=
  let chunk := i.val / 4
  let off := i.val % 4
  have hoff4 : off < 4 := Nat.mod_lt i.val (by decide)
  have hoff8 : off < 8 := Nat.lt_trans hoff4 (by decide)
  have hoff48 : 4 + off < 8 := Nat.add_lt_add_left hoff4 4
  match chunk with
  | 0 => satNarrowI32ToI16 (a ⟨off, hoff8⟩)
  | 1 => satNarrowI32ToI16 (b ⟨off, hoff8⟩)
  | 2 => satNarrowI32ToI16 (a ⟨4 + off, hoff48⟩)
  | _ => satNarrowI32ToI16 (b ⟨4 + off, hoff48⟩)

/-- Apply a 4-chunk 64-bit permutation (`4` `int16` lanes per 64-bit chunk) to a 16-lane vector. -/
def applyChunkPerm4 (p : Fin 4 → Fin 4) (v : Fin 16 → Int) (i : Fin 16) : Int :=
  let src := p ⟨i.val / 4, div4_lt4 i⟩
  v ⟨4 * src.val + i.val % 4, chunk4_off_lt16 src.isLt⟩

/-- Contiguous Arm Neon `vqmovn_s32(a) || vqmovn_s32(b)` over 32 lanes (`16 + 16`). -/
def neonVqmovn32 (a b : Fin 16 → Int) (i : Fin 32) : Int :=
  if h : i.val < 16 then
    satNarrowI32ToI16 (a ⟨i.val, h⟩)
  else
    satNarrowI32ToI16 (b ⟨i.val - 16, Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt h) i.isLt⟩)

/-- Raw AVX-512 128-bit in-lane `_mm512_packs_epi32(a, b)` over 32 lanes (`4 × 128`-bit lanes). -/
def avx512PacksEpi32 (a b : Fin 16 → Int) (i : Fin 32) : Int :=
  let lane128 := i.val / 8
  let sub := (i.val % 8) / 4
  let off := i.val % 4
  if sub = 0 then
    satNarrowI32ToI16 (a ⟨4 * lane128 + off, lane128_off_lt16 i⟩)
  else
    satNarrowI32ToI16 (b ⟨4 * lane128 + off, lane128_off_lt16 i⟩)

/-- Apply an 8-chunk 64-bit permutation (`_mm512_permutexvar_epi64`) to a 32-lane `int16` ZMM register. -/
def applyChunkPerm8 (p : Fin 8 → Fin 8) (v : Fin 32 → Int) (i : Fin 32) : Int :=
  let src := p ⟨i.val / 4, div4_lt8 i⟩
  v ⟨4 * src.val + i.val % 4, chunk8_off_lt32 src.isLt⟩

/-- Signed saturating narrowing always stays within `[-32768, 32767]`. -/
theorem satNarrowI32ToI16_bounds (x : Int) :
    -32768 ≤ satNarrowI32ToI16 x ∧ satNarrowI32ToI16 x ≤ 32767 := by
  unfold satNarrowI32ToI16
  by_cases h1 : x < -32768
  · simp only [h1, ↓reduceIte]
    exact ⟨Int.le_refl _, by decide⟩
  · simp only [h1, ↓reduceIte]
    by_cases h2 : 32767 < x
    · simp only [h2, ↓reduceIte]
      exact ⟨by decide, Int.le_refl _⟩
    · simp only [h2, ↓reduceIte]
      exact ⟨Int.not_lt.mp h1, Int.not_lt.mp h2⟩

/-- Signed saturating narrowing is the identity on in-range `int16` values. -/
theorem satNarrowI32ToI16_in_range (x : Int) (hlo : -32768 ≤ x) (hhi : x ≤ 32767) :
    satNarrowI32ToI16 x = x := by
  unfold satNarrowI32ToI16
  have h1 : ¬ x < -32768 := Int.not_lt.mpr hlo
  have h2 : ¬ 32767 < x := Int.not_lt.mpr hhi
  simp [h1, h2]

/-- Signed saturating narrowing is idempotent. -/
theorem satNarrowI32ToI16_idempotent (x : Int) :
    satNarrowI32ToI16 (satNarrowI32ToI16 x) = satNarrowI32ToI16 x := by
  have hb := satNarrowI32ToI16_bounds x
  exact satNarrowI32ToI16_in_range (satNarrowI32ToI16 x) hb.1 hb.2

/-- Signed saturating narrowing is monotone (`x <= y -> sat(x) <= sat(y)`). -/
theorem satNarrowI32ToI16_monotone (x y : Int) (hxy : x ≤ y) :
    satNarrowI32ToI16 x ≤ satNarrowI32ToI16 y := by
  have hby := satNarrowI32ToI16_bounds y
  have hbx := satNarrowI32ToI16_bounds x
  unfold satNarrowI32ToI16
  by_cases hx1 : x < -32768
  · simp only [hx1, ↓reduceIte]
    exact hby.1
  · simp only [hx1, ↓reduceIte]
    by_cases hx2 : 32767 < x
    · simp only [hx2, ↓reduceIte]
      have hy2 : 32767 < y := Int.lt_of_lt_of_le hx2 hxy
      have hy1 : ¬ y < -32768 := Int.not_lt.mpr (Int.le_trans (by decide) (Int.le_of_lt hy2))
      simp only [hy1, hy2, ↓reduceIte]
      exact Int.le_refl _
    · simp only [hx2, ↓reduceIte]
      have hxlo : -32768 ≤ x := Int.not_lt.mp hx1
      have hxhi : x ≤ 32767 := Int.not_lt.mp hx2
      have hy1 : ¬ y < -32768 := Int.not_lt.mpr (Int.le_trans hxlo hxy)
      simp only [hy1, ↓reduceIte]
      by_cases hy2 : 32767 < y
      · simp only [hy2, ↓reduceIte]
        exact hxhi
      · simp only [hy2, ↓reduceIte]
        exact hxy

/-- SC2 (AVX2 16-lane): `_mm256_packs_epi32(a, b)` followed by `vpermq 0xD8` equals
    contiguous Neon `vqmovn_s32(a) || vqmovn_s32(b)` across all 16 lanes. -/
theorem avx2_packs_vpermq_0xD8_eq_neon_vqmovn (a b : Fin 8 → Int) :
    ∀ i : Fin 16, applyChunkPerm4 perm0xD8Fn (avx2PacksEpi32 a b) i = neonVqmovn16 a b i :=
  fin16_cases _
    rfl rfl rfl rfl rfl rfl rfl rfl
    rfl rfl rfl rfl rfl rfl rfl rfl

/-- SC2 (AVX-512 32-lane): `_mm512_packs_epi32(a, b)` followed by `_mm512_permutexvar_epi64`
    with `[0, 2, 4, 6, 1, 3, 5, 7]` equals contiguous Neon `vqmovn_s32(a) || vqmovn_s32(b)`
    across all 32 lanes bit-for-bit. -/
theorem avx512_packs_permutexvar_eq_neon_vqmovn (a b : Fin 16 → Int) :
    ∀ i : Fin 32, applyChunkPerm8 permZmmUnshuffleFn (avx512PacksEpi32 a b) i = neonVqmovn32 a b i :=
  fin32_cases _
    rfl rfl rfl rfl rfl rfl rfl rfl
    rfl rfl rfl rfl rfl rfl rfl rfl
    rfl rfl rfl rfl rfl rfl rfl rfl
    rfl rfl rfl rfl rfl rfl rfl rfl

/-- BUG2 Refutation: Raw `avx2PacksEpi32` without `vpermq 0xD8` scrambles lane 4
    (Neon outputs `5` while raw `packs_epi32` outputs `100`). -/
theorem bug2_raw_packs_scrambles_lane4 :
    ∃ (a b : Fin 8 → Int),
      neonVqmovn16 a b ⟨4, by decide⟩ = 5 ∧
      avx2PacksEpi32 a b ⟨4, by decide⟩ = 100 ∧
      avx2PacksEpi32 a b ⟨4, by decide⟩ ≠ neonVqmovn16 a b ⟨4, by decide⟩ := by
  refine ⟨fun i => Int.ofNat (i.val + 1), fun i => Int.ofNat (100 + i.val), ?_, ?_, ?_⟩ <;> decide

/-- Wrapping-narrow Refutation: Unsigned/wrapping truncation diverges from signed saturating narrow
    at `x = 40000` (`sat = 32767` vs `wrap = -25536`). -/
theorem bug_wrapping_narrow_ne_sat :
    satNarrowI32ToI16 40000 = 32767 ∧
    wrapNarrowI32ToI16 40000 = -25536 ∧
    wrapNarrowI32ToI16 40000 ≠ satNarrowI32ToI16 40000 := by
  decide

end SIMDCert
