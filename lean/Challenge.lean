import SIMDCert

/-!
# The Theorems of SIMDCert, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib, `0` `Classical.choice`):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `UInt8`, `UInt64`,
  `Fin`, `List`).
- Each theorem `example` restates all 28 audited headline theorems across the core `ParamVecIR`
  non-vacuity witness and all five soundness claims (`SC1`–`SC5`) plus their constructive
  refutations (`BUG1`–`BUG5`) with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Quot.sound}` (`15` zero-axiom, `11` `[propext]`-only,
  `2` `[propext, Quot.sound]`; `0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

open SIMDCert

namespace SIMDCert.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example (cfg : StripMineCfg) : cfg.Valid = (cfg.vlMax ≥ 1) := rfl

example : AES_MAT_ZEN5 = 0xF1E3C78F1F3E7CF8 := rfl
example : AES_IMM8 = 0x63 := rfl
example : AES_MAT_BUG3_REVERSED = 0xF87C3E1F8FC7E3F1 := rfl

example (rem vlMax : Nat) : stepVl rem vlMax = min rem vlMax := rfl
example (pos rem vlMax : Nat) :
    evalStripMineStep pos rem vlMax =
      (pos + stepVl rem vlMax, rem - stepVl rem vlMax, stepVl rem vlMax) := rfl

example (vals : Nat → Int) (pos : Nat) : scalarRangeSum vals pos 0 = 0 := rfl
example (vals : Nat → Int) (pos len : Nat) :
    scalarRangeSum vals pos (len + 1) = scalarRangeSum vals pos len + vals (pos + len) := rfl

example (vals : Nat → Int) (pos vl j : Nat) :
    maskzLane vals pos vl j = (if j < vl then vals (pos + j) else 0) := rfl

example (oldDst newVals : Nat → Int) (pos vl j : Nat) :
    tailUndisturbedLane oldDst newVals pos vl j =
      (if j < vl then newVals (pos + j) else oldDst j) := rfl

example (vals : Nat → Int) (pos j : Nat) :
    unmaskedLane vals pos j = vals (pos + j) := rfl

example (vals : Nat → Int) (pos vl : Nat) : maskzVecSum vals pos vl 0 = 0 := rfl
example (vals : Nat → Int) (pos vl k : Nat) :
    maskzVecSum vals pos vl (k + 1) = maskzVecSum vals pos vl k + maskzLane vals pos vl k := rfl

example (vals : Nat → Int) (pos : Nat) : unmaskedVecSum vals pos 0 = 0 := rfl
example (vals : Nat → Int) (pos k : Nat) :
    unmaskedVecSum vals pos (k + 1) = unmaskedVecSum vals pos k + unmaskedLane vals pos k := rfl

example (vals : Nat → Int) (n vlMax : Nat) :
    stripMineReduce vals n vlMax = stripMineReduceFuel vals 0 n vlMax n := rfl

example (x : Int) :
    satNarrowI32ToI16 x = (if x < -32768 then -32768 else if 32767 < x then 32767 else x) := rfl

example (x : Int) :
    wrapNarrowI32ToI16 x = (let m := x % 65536; if m ≥ 32768 then m - 65536 else m) := rfl

example :
    perm0xD8Fn ⟨0, by decide⟩ = ⟨0, by decide⟩ ∧
    perm0xD8Fn ⟨1, by decide⟩ = ⟨2, by decide⟩ ∧
    perm0xD8Fn ⟨2, by decide⟩ = ⟨1, by decide⟩ ∧
    perm0xD8Fn ⟨3, by decide⟩ = ⟨3, by decide⟩ :=
  ⟨rfl, rfl, rfl, rfl⟩

example :
    permZmmUnshuffleFn ⟨0, by decide⟩ = ⟨0, by decide⟩ ∧
    permZmmUnshuffleFn ⟨1, by decide⟩ = ⟨2, by decide⟩ ∧
    permZmmUnshuffleFn ⟨2, by decide⟩ = ⟨4, by decide⟩ ∧
    permZmmUnshuffleFn ⟨3, by decide⟩ = ⟨6, by decide⟩ ∧
    permZmmUnshuffleFn ⟨4, by decide⟩ = ⟨1, by decide⟩ ∧
    permZmmUnshuffleFn ⟨5, by decide⟩ = ⟨3, by decide⟩ ∧
    permZmmUnshuffleFn ⟨6, by decide⟩ = ⟨5, by decide⟩ ∧
    permZmmUnshuffleFn ⟨7, by decide⟩ = ⟨7, by decide⟩ :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

example (b : UInt8) (k : Nat) : u8Bit b k = ((b.toNat >>> k) % 2 == 1) := rfl
example (A : UInt64) (r : Nat) : matRowByte A r = UInt8.ofNat ((A.toNat >>> (8 * r)) % 256) := rfl
example (v : UInt8) :
    parity8 v =
      (u8Bit v 0 ^^ u8Bit v 1 ^^ u8Bit v 2 ^^ u8Bit v 3 ^^
       u8Bit v 4 ^^ u8Bit v 5 ^^ u8Bit v 6 ^^ u8Bit v 7) := rfl

example (x : UInt8) (A : UInt64) (imm8 : UInt8) :
    gf2p8AffineByte x A imm8 =
      pack8
        (parity8 (u8And x (matRowByte A 7)) ^^ u8Bit imm8 0)
        (parity8 (u8And x (matRowByte A 6)) ^^ u8Bit imm8 1)
        (parity8 (u8And x (matRowByte A 5)) ^^ u8Bit imm8 2)
        (parity8 (u8And x (matRowByte A 4)) ^^ u8Bit imm8 3)
        (parity8 (u8And x (matRowByte A 3)) ^^ u8Bit imm8 4)
        (parity8 (u8And x (matRowByte A 2)) ^^ u8Bit imm8 5)
        (parity8 (u8And x (matRowByte A 1)) ^^ u8Bit imm8 6)
        (parity8 (u8And x (matRowByte A 0)) ^^ u8Bit imm8 7) := rfl

example (a b : UInt8) : gf256Mul a b = UInt8.ofNat (gf256MulNat a.toNat b.toNat) := rfl
example (a : UInt8) : gf256Inv a = UInt8.ofNat ((GF256_INV_PACKED >>> (8 * a.toNat)) % 256) := rfl
example (x : UInt8) (A : UInt64) (imm8 : UInt8) :
    vgf2p8AffineInvByte x A imm8 = gf2p8AffineByte (gf256Inv x) A imm8 := rfl
example (x : UInt8) : fips197SboxSpec x = fips197AffineSpec (gf256Inv x) := rfl
example (f : Fin 16 → Fin 16) (s : Fin 16 → UInt8) (i : Fin 16) :
    permState f s i = s (f i) := rfl

example :
    GFNI_H6_PARITY = 0x293E263B1A2F0000 ∧
    GFNI_H6_LO = 0x010204081020293E ∧
    GFNI_H6_HI = 0x263B1A2F00000000 :=
  ⟨rfl, rfl, rfl⟩

example : INT64_MAX = 9223372036854775807 := rfl
example : FP32_EXACT_INT_MAX = 16777216 := rfl
example (m tileI tm : Nat) : clampedTileLen m tileI tm = min tm (m - tileI) := rfl
example (m tileI r : Nat) : tileAccessValid m tileI r = (tileI + r < m) := rfl
example (a b : Nat) : fp32AddNatRNE a b = fp32RoundNatRNE (a + b) := rfl
example (k : Nat) : fp32RoundHalfRNE k = (if k % 2 = 0 then k else k + 1) := rfl
example (k : Nat) : fp32RoundHalfRTN k = k := rfl

example : CTObs.empty = { memAddrs := [], branchBits := [], maskBits := [] } := rfl
example (a b : CTObs) :
    CTObs.append a b =
      { memAddrs := a.memAddrs ++ b.memAddrs
        branchBits := a.branchBits ++ b.branchBits
        maskBits := a.maskBits ++ b.maskBits } := rfl
example : isCTSafe [] = True := rfl
example (inst : CTInst) (rest : List CTInst) :
    isCTSafe (inst :: rest) = (inst.isSafe ∧ isCTSafe rest) := rfl
example (pub : Nat) (sec : Nat → UInt8) : evalProgObs [] pub sec = CTObs.empty := rfl
example (inst : CTInst) (rest : List CTInst) (pub : Nat) (sec : Nat → UInt8) :
    evalProgObs (inst :: rest) pub sec =
      CTObs.append (evalInstObs inst pub sec) (evalProgObs rest pub sec) := rfl

/-! ## Core IR Non-Vacuity Witness (`ParamVecIR.lean`) -/

example : ∃ cfg : StripMineCfg, cfg.Valid ∧ cfg.tailPolicy = .maskZero :=
  exists_valid_stripmine

/-! ## Theorem Family SC1: Parametric VLA Strip-Mining & Tail-Zeroing (`VLAStripMineSoundness.lean`) -/

example (pos rem vlMax : Nat) (hrem : rem > 0) (hvl : vlMax ≥ 1) :
    (evalStripMineStep pos rem vlMax).2.1 < rem :=
  stripMine_terminates pos rem vlMax hrem hvl

example (pos rem n vlMax : Nat) (hinv : pos + rem = n) :
    let st := evalStripMineStep pos rem vlMax
    st.1 + st.2.1 = n ∧ st.1 ≤ n ∧ pos + st.2.2 ≤ n :=
  stripMine_in_bounds pos rem n vlMax hinv

example (oldDst newVals : Nat → Int) (pos vl j : Nat) (hj : vl ≤ j) :
    tailUndisturbedLane oldDst newVals pos vl j = oldDst j :=
  tailUndisturbed_preserves_inactive oldDst newVals pos vl j hj

example (vals : Nat → Int) (n vlMax : Nat) (hvl : vlMax ≥ 1) :
    stripMineReduce vals n vlMax = scalarRangeSum vals 0 n :=
  stripMineReduce_eq_scalarSum vals n vlMax hvl

example : ∃ (vals : Nat → Int), unmaskedVecSum vals 0 16 ≠ scalarRangeSum vals 0 1 :=
  bug1_unmasked_tail_refutation

/-! ## Theorem Family SC2: Saturating Narrow & Cross-Lane Fixup (`LanePermAndSaturating.lean`) -/

example (x : Int) :
    -32768 ≤ satNarrowI32ToI16 x ∧ satNarrowI32ToI16 x ≤ 32767 :=
  satNarrowI32ToI16_bounds x

example (a b : Fin 8 → Int) :
    ∀ i : Fin 16, applyChunkPerm4 perm0xD8Fn (avx2PacksEpi32 a b) i = neonVqmovn16 a b i :=
  avx2_packs_vpermq_0xD8_eq_neon_vqmovn a b

example (a b : Fin 16 → Int) :
    ∀ i : Fin 32, applyChunkPerm8 permZmmUnshuffleFn (avx512PacksEpi32 a b) i = neonVqmovn32 a b i :=
  avx512_packs_permutexvar_eq_neon_vqmovn a b

example :
    ∃ (a b : Fin 8 → Int),
      neonVqmovn16 a b ⟨4, by decide⟩ = 5 ∧
      avx2PacksEpi32 a b ⟨4, by decide⟩ = 100 ∧
      avx2PacksEpi32 a b ⟨4, by decide⟩ ≠ neonVqmovn16 a b ⟨4, by decide⟩ :=
  bug2_raw_packs_scrambles_lane4

example :
    satNarrowI32ToI16 40000 = 32767 ∧
    wrapNarrowI32ToI16 40000 = -25536 ∧
    wrapNarrowI32ToI16 40000 ≠ satNarrowI32ToI16 40000 :=
  bug_wrapping_narrow_ne_sat

/-! ## Theorem Family SC3: Zen 5 GFNI Byte Algebra, FIPS-197 AES-128 & Fixslicing (`GFNIAndFixslicedAES.lean`) -/

example (x y : UInt8) (A : UInt64) :
    gf2p8AffineByte (u8Xor x y) A 0 =
    u8Xor (gf2p8AffineByte x A 0) (gf2p8AffineByte y A 0) :=
  gf2p8AffineByte_xor x y A

example :
    ∀ x : Fin 256, x.val ≠ 0 →
      gf256Mul (UInt8.ofNat x.val) (gf256Inv (UInt8.ofNat x.val)) = 1 :=
  gf256_mul_inv_all_nonzero

example :
    ∀ x : Fin 256,
      vgf2p8AffineInvByte (UInt8.ofNat x.val) AES_MAT_ZEN5 AES_IMM8 =
      fips197SboxSpec (UInt8.ofNat x.val) :=
  zen5_gfni_eq_fips197_all256

example :
    gf2p8AffineByte 0x00 AES_MAT_BUG3_REVERSED AES_IMM8 = gf2p8AffineByte 0x00 AES_MAT_ZEN5 AES_IMM8 ∧
    gf2p8AffineByte 0xFF AES_MAT_BUG3_REVERSED AES_IMM8 = gf2p8AffineByte 0xFF AES_MAT_ZEN5 AES_IMM8 ∧
    gf2p8AffineByte 0xD7 AES_MAT_ZEN5 AES_IMM8 = 0x87 ∧
    gf2p8AffineByte 0xD7 AES_MAT_BUG3_REVERSED AES_IMM8 = 0x44 ∧
    gf2p8AffineByte 0xD7 AES_MAT_BUG3_REVERSED AES_IMM8 ≠ gf2p8AffineByte 0xD7 AES_MAT_ZEN5 AES_IMM8 :=
  bug3_reversed_agrees_00_FF_corrupts_D7

example (r : Fin 4) (s : Fin 16 → UInt8) (i : Fin 16) :
    permState (unfixsliceFrameIdx r) (permState (fixsliceFrameIdx r) s) i = s i :=
  fixslice_frame_roundtrip r s i

example (s : Fin 16 → UInt8) (i : Fin 16) :
    permState shiftRowsIdx (permState shiftRowsIdx
      (permState shiftRowsIdx (permState shiftRowsIdx s))) i = s i :=
  fixslice_shiftRows_period4 s i

example : checkAll64H6 = true :=
  hexacode_gfni_sanity_all64

example : checkG24Basis = true :=
  golay_g24_gfni_basis_sanity

/-! ## Theorem Family SC4: MLIR Clamped Register Tiles & IEEE-754 `FP32` Envelope (`MLIRTileAndFPEnvelope.lean`) -/

example (m tileI tm r : Nat) (htile : tileI < m) (hr : r < clampedTileLen m tileI tm) :
    tileAccessValid m tileI r :=
  clampedTile_in_bounds m tileI tm r htile hr

example (i j m n stride : Nat)
    (hi : i < m) (hj : j < n) (hsn : n ≤ stride) (hprod : m * stride ≤ INT64_MAX) :
    i * stride + j < INT64_MAX :=
  stride_offset_no_int64_overflow i j m n stride hi hj hsn hprod

example : ¬ tileAccessValid 17 16 1 :=
  bug4a_unclamped_tile_oob

example (n : Nat) (hn : n ≤ FP32_EXACT_INT_MAX) :
    fp32RoundNatRNE n = n :=
  fp32_exact_int_up_to_2_24 n hn

example :
    fp32AddNatRNE (fp32AddNatRNE FP32_EXACT_INT_MAX 1) 1 = FP32_EXACT_INT_MAX ∧
    fp32AddNatRNE FP32_EXACT_INT_MAX (fp32AddNatRNE 1 1) = FP32_EXACT_INT_MAX + 2 ∧
    fp32AddNatRNE (fp32AddNatRNE FP32_EXACT_INT_MAX 1) 1 ≠
      fp32AddNatRNE FP32_EXACT_INT_MAX (fp32AddNatRNE 1 1) :=
  fp32_reassoc_fails_at_2_24

example :
    fp32RoundHalfRNE (FP32_EXACT_INT_MAX - 1) = FP32_EXACT_INT_MAX ∧
    fp32RoundHalfRTN (FP32_EXACT_INT_MAX - 1) = FP32_EXACT_INT_MAX - 1 ∧
    fp32RoundHalfRNE (FP32_EXACT_INT_MAX - 1) ≠ fp32RoundHalfRTN (FP32_EXACT_INT_MAX - 1) :=
  fp32_rne_ne_rtn_at_binade_half

/-! ## Theorem Family SC5: Constant-Time Non-Interference (`ConstantTimeNonInterference.lean`) -/

example (prog : List CTInst) (hsafe : isCTSafe prog)
    (pub : Nat) (s1 s2 : Nat → UInt8) :
    evalProgObs prog pub s1 = evalProgObs prog pub s2 :=
  ctProgram_noninterference prog hsafe pub s1 s2

example (pub : Nat) (s1 s2 : Nat → UInt8) :
    evalProgObs zen5GfniAesRoundProg pub s1 = evalProgObs zen5GfniAesRoundProg pub s2 :=
  zen5_gfni_aes_noninterference pub s1 s2

example :
    ¬ (∀ s1 s2 : Nat → UInt8,
        evalProgObs [.tboxSecretLookup 0 0] 0 s1 =
        evalProgObs [.tboxSecretLookup 0 0] 0 s2) :=
  bug5_tbox_cacheline_breaks_noninterference

/-! ## Strict Exact Axiom Pinning (`⊆ {propext, Quot.sound}`, `0 Classical.choice`, `0 sorryAx`) -/

/-- info: 'SIMDCert.exists_valid_stripmine' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.exists_valid_stripmine

/-- info: 'SIMDCert.stripMine_terminates' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.stripMine_terminates

/-- info: 'SIMDCert.stripMine_in_bounds' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.stripMine_in_bounds

/-- info: 'SIMDCert.tailUndisturbed_preserves_inactive' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.tailUndisturbed_preserves_inactive

/-- info: 'SIMDCert.stripMineReduce_eq_scalarSum' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.stripMineReduce_eq_scalarSum

/-- info: 'SIMDCert.bug1_unmasked_tail_refutation' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.bug1_unmasked_tail_refutation

/-- info: 'SIMDCert.satNarrowI32ToI16_bounds' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.satNarrowI32ToI16_bounds

/-- info: 'SIMDCert.avx2_packs_vpermq_0xD8_eq_neon_vqmovn' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.avx2_packs_vpermq_0xD8_eq_neon_vqmovn

/-- info: 'SIMDCert.avx512_packs_permutexvar_eq_neon_vqmovn' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.avx512_packs_permutexvar_eq_neon_vqmovn

/-- info: 'SIMDCert.bug2_raw_packs_scrambles_lane4' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.bug2_raw_packs_scrambles_lane4

/-- info: 'SIMDCert.bug_wrapping_narrow_ne_sat' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.bug_wrapping_narrow_ne_sat

/-- info: 'SIMDCert.gf2p8AffineByte_xor' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.gf2p8AffineByte_xor

/-- info: 'SIMDCert.gf256_mul_inv_all_nonzero' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.gf256_mul_inv_all_nonzero

/-- info: 'SIMDCert.zen5_gfni_eq_fips197_all256' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.zen5_gfni_eq_fips197_all256

/-- info: 'SIMDCert.bug3_reversed_agrees_00_FF_corrupts_D7' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.bug3_reversed_agrees_00_FF_corrupts_D7

/-- info: 'SIMDCert.fixslice_frame_roundtrip' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.fixslice_frame_roundtrip

/-- info: 'SIMDCert.fixslice_shiftRows_period4' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.fixslice_shiftRows_period4

/-- info: 'SIMDCert.hexacode_gfni_sanity_all64' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.hexacode_gfni_sanity_all64

/-- info: 'SIMDCert.golay_g24_gfni_basis_sanity' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.golay_g24_gfni_basis_sanity

/-- info: 'SIMDCert.clampedTile_in_bounds' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.clampedTile_in_bounds

/-- info: 'SIMDCert.stride_offset_no_int64_overflow' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.stride_offset_no_int64_overflow

/-- info: 'SIMDCert.bug4a_unclamped_tile_oob' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.bug4a_unclamped_tile_oob

/-- info: 'SIMDCert.fp32_exact_int_up_to_2_24' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.fp32_exact_int_up_to_2_24

/-- info: 'SIMDCert.fp32_reassoc_fails_at_2_24' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.fp32_reassoc_fails_at_2_24

/-- info: 'SIMDCert.fp32_rne_ne_rtn_at_binade_half' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.fp32_rne_ne_rtn_at_binade_half

/-- info: 'SIMDCert.ctProgram_noninterference' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.ctProgram_noninterference

/-- info: 'SIMDCert.zen5_gfni_aes_noninterference' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.zen5_gfni_aes_noninterference

/-- info: 'SIMDCert.bug5_tbox_cacheline_breaks_noninterference' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SIMDCert.bug5_tbox_cacheline_breaks_noninterference

end SIMDCert.Challenge
