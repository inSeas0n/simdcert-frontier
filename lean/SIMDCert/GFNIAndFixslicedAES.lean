/-
SIMDCert — Module 4: GFNIAndFixslicedAES (SC3 + BUG3)
Hardware-faithful Zen 5 `gf2p8AffineByte` semantics, universal F2-linearity over all
2^64 matrices, GF(2^8) / 0x11B multiplicative inverse, exhaustive all-256-byte FIPS-197
AES S-box equivalence for `0xF1E3C78F1F3E7CF8` / `imm8 = 0x63`, Fixsliced round-frame
algebra, Hexacode H6 / Curtis MOG Golay G24 GFNI sanity theorems, and BUG3 refutation.
Pure Init Lean 4.37.0 (zero Mathlib, zero Classical.choice — constructive byte algebra).
-/
import SIMDCert.ParamVecIR

namespace SIMDCert

/-- Buggy LSB-row-first packing of the AES affine matrix (`BUG3` control). -/
def AES_MAT_BUG3_REVERSED : UInt64 := 0xF87C3E1F8FC7E3F1

/-- Extract bit `k` (0 = LSB) of a `UInt8` constructively (`0 Classical.choice`). -/
def u8Bit (b : UInt8) (k : Nat) : Bool :=
  (b.toNat >>> k) % 2 == 1

/-- Extract byte `r` (`0 <= r <= 7`, little-endian) of a `UInt64` matrix `A`. -/
def matRowByte (A : UInt64) (r : Nat) : UInt8 :=
  UInt8.ofNat ((A.toNat >>> (8 * r)) % 256)

/-- Exact 8-bit XOR parity of a `UInt8`. -/
def parity8 (v : UInt8) : Bool :=
  u8Bit v 0 ^^ u8Bit v 1 ^^ u8Bit v 2 ^^ u8Bit v 3 ^^
  u8Bit v 4 ^^ u8Bit v 5 ^^ u8Bit v 6 ^^ u8Bit v 7

/-- Constructive bit-weight helper `if b then w else 0`. -/
def bitWeight (b : Bool) (w : Nat) : Nat :=
  if b then w else 0

/-- Pack 8 bits `(b0 .. b7)` (LSB to MSB) into a `UInt8` constructively (`0 Classical.choice`). -/
def pack8 (b0 b1 b2 b3 b4 b5 b6 b7 : Bool) : UInt8 :=
  UInt8.ofNat (bitWeight b0 1 + bitWeight b1 2 + bitWeight b2 4 + bitWeight b3 8 +
               bitWeight b4 16 + bitWeight b5 32 + bitWeight b6 64 + bitWeight b7 128)

/-- Constructive bitwise XOR on `UInt8` (`0 Classical.choice`). -/
def u8Xor (a b : UInt8) : UInt8 :=
  pack8 (u8Bit a 0 ^^ u8Bit b 0) (u8Bit a 1 ^^ u8Bit b 1)
        (u8Bit a 2 ^^ u8Bit b 2) (u8Bit a 3 ^^ u8Bit b 3)
        (u8Bit a 4 ^^ u8Bit b 4) (u8Bit a 5 ^^ u8Bit b 5)
        (u8Bit a 6 ^^ u8Bit b 6) (u8Bit a 7 ^^ u8Bit b 7)

/-- Constructive bitwise AND on `UInt8` (`0 Classical.choice`). -/
def u8And (a b : UInt8) : UInt8 :=
  pack8 (u8Bit a 0 && u8Bit b 0) (u8Bit a 1 && u8Bit b 1)
        (u8Bit a 2 && u8Bit b 2) (u8Bit a 3 && u8Bit b 3)
        (u8Bit a 4 && u8Bit b 4) (u8Bit a 5 && u8Bit b 5)
        (u8Bit a 6 && u8Bit b 6) (u8Bit a 7 && u8Bit b 7)

/-- Hardware-faithful Zen 5 `vgf2p8affineqb` byte semantics:
    `out_bit[7 - r] = parity8(x & rowByte(A, r)) ^ imm8_bit[7 - r]` for `r in 0..7`. -/
def gf2p8AffineByte (x : UInt8) (A : UInt64) (imm8 : UInt8) : UInt8 :=
  let o7 := parity8 (u8And x (matRowByte A 0)) ^^ u8Bit imm8 7
  let o6 := parity8 (u8And x (matRowByte A 1)) ^^ u8Bit imm8 6
  let o5 := parity8 (u8And x (matRowByte A 2)) ^^ u8Bit imm8 5
  let o4 := parity8 (u8And x (matRowByte A 3)) ^^ u8Bit imm8 4
  let o3 := parity8 (u8And x (matRowByte A 4)) ^^ u8Bit imm8 3
  let o2 := parity8 (u8And x (matRowByte A 5)) ^^ u8Bit imm8 2
  let o1 := parity8 (u8And x (matRowByte A 6)) ^^ u8Bit imm8 1
  let o0 := parity8 (u8And x (matRowByte A 7)) ^^ u8Bit imm8 0
  pack8 o0 o1 o2 o3 o4 o5 o6 o7

/-- Constructive single-bit XOR contribution at weight `w` (`0 Classical.choice`). -/
def xorBitW (a b w : Nat) : Nat :=
  if ((a / w) % 2) != ((b / w) % 2) then w else 0

/-- Constructive 8-bit XOR on `Nat` (`a, b < 256`, `0 Classical.choice`, unboxed arithmetic). -/
def xorByteNat (a b : Nat) : Nat :=
  xorBitW a b 1 + xorBitW a b 2 + xorBitW a b 4 + xorBitW a b 8 +
  xorBitW a b 16 + xorBitW a b 32 + xorBitW a b 64 + xorBitW a b 128

/-- Multiplication by `x` (`0x02`) in `GF(2^8) / (x^8 + x^4 + x^3 + x + 1)` on `Nat`. -/
def gf256XtimeNat (a : Nat) : Nat :=
  let s := (a * 2) % 256
  if a ≥ 128 then xorByteNat s 0x1B else s

/-- Unrolled 8-step multiplication in `GF(2^8) / 0x11B` on `Nat` (`0 Classical.choice`). -/
def gf256MulNat (a b : Nat) : Nat :=
  let p0 := if b % 2 = 1 then a else 0
  let a1 := gf256XtimeNat a
  let p1 := if (b / 2) % 2 = 1 then xorByteNat p0 a1 else p0
  let a2 := gf256XtimeNat a1
  let p2 := if (b / 4) % 2 = 1 then xorByteNat p1 a2 else p1
  let a3 := gf256XtimeNat a2
  let p3 := if (b / 8) % 2 = 1 then xorByteNat p2 a3 else p2
  let a4 := gf256XtimeNat a3
  let p4 := if (b / 16) % 2 = 1 then xorByteNat p3 a4 else p3
  let a5 := gf256XtimeNat a4
  let p5 := if (b / 32) % 2 = 1 then xorByteNat p4 a5 else p4
  let a6 := gf256XtimeNat a5
  let p6 := if (b / 64) % 2 = 1 then xorByteNat p5 a6 else p5
  let a7 := gf256XtimeNat a6
  if (b / 128) % 2 = 1 then xorByteNat p6 a7 else p6

/-- Packed 2048-bit constructive `GF(2^8) / 0x11B` inverse witness (`byte i = inv(i)`, `0 -> 0`).
    Every nonzero entry is machine-checked inside the Lean kernel by `gf256_mul_inv_all_nonzero`
    (`x * inv(x) = 1`), giving O(1) GMP shift lookup with zero trust in the packed literal. -/
def GF256_INV_PACKED : Nat :=
  0x1C411ACDA07D9CDD8C0346683438235BB31E505DE3D74E08ADCF0EC6EBD60DB16B90F89DD5C48B94EAE2DBC563AE077AE6ACFC1B045327A90FE4D4DAA32F280B5786BCBD3D768EA571787511EF1FE00C62D2E7CE4A12C8264865B88FC32E7CFB9A89DCF9889F142A72848AD86D326ADEA4B902F7D9959E9B56BE7396807F7E838281FAA106D070B63CBAB5108597B7793B219333DF9147F44336A649D3AF5E161761EC51F0223E18BF87244CCA055CED09E9255413AB64A769F5312D6737FE1D1959BB776F2035F2426639F36C92452CC2A2443015980AC1C9A84D55F15A6E3AB2EE40FFCCFD3F585F602B994BAAB474C7E5E1B0C0294FE8D17B52CBF68D0100

/-- Multiplication in `GF(2^8) / 0x11B` on `UInt8`. -/
def gf256Mul (a b : UInt8) : UInt8 :=
  UInt8.ofNat (gf256MulNat a.toNat b.toNat)

/-- Multiplicative inverse in `GF(2^8) / 0x11B` on `UInt8` (`0 -> 0`). -/
def gf256Inv (a : UInt8) : UInt8 :=
  UInt8.ofNat ((GF256_INV_PACKED >>> (8 * a.toNat)) % 256)

/-- Hardware-faithful Zen 5 `vgf2p8affineinvqb(x, A, imm8)` byte semantics. -/
def vgf2p8AffineInvByte (x : UInt8) (A : UInt64) (imm8 : UInt8) : UInt8 :=
  gf2p8AffineByte (gf256Inv x) A imm8

/-- Direct FIPS-197 Section 5.1.1 affine transformation on byte `b`. -/
def fips197AffineSpec (b : UInt8) : UInt8 :=
  let bit (i : Nat) : Bool :=
    u8Bit b i ^^ u8Bit b ((i + 4) % 8) ^^ u8Bit b ((i + 5) % 8) ^^
    u8Bit b ((i + 6) % 8) ^^ u8Bit b ((i + 7) % 8) ^^ u8Bit AES_IMM8 i
  pack8 (bit 0) (bit 1) (bit 2) (bit 3) (bit 4) (bit 5) (bit 6) (bit 7)

/-- Direct FIPS-197 AES S-box specification (`fips197AffineSpec (gf256Inv x)`). -/
def fips197SboxSpec (x : UInt8) : UInt8 :=
  fips197AffineSpec (gf256Inv x)

/-- Depth-`d` balanced binary-tree checker over `[lo, lo + 2^d)` (pure constructive `Init`). -/
def checkTree (p : UInt8 → Bool) (lo : Nat) : Nat → Bool
  | 0 => p (UInt8.ofNat lo)
  | d + 1 => checkTree p lo d && checkTree p (lo + 2 ^ d) d

/-- Constructive soundness of `checkTree` (`0 Classical.choice`). -/
theorem checkTree_sound (p : UInt8 → Bool) :
    ∀ d lo : Nat, checkTree p lo d = true →
      ∀ k : Nat, lo ≤ k → k < lo + 2 ^ d → p (UInt8.ofNat k) = true
  | 0, lo, h, k, hlo, hhi => by
    have hk : k = lo := Nat.le_antisymm (Nat.le_of_lt_succ hhi) hlo
    subst hk
    exact h
  | d + 1, lo, h, k, hlo, hhi => by
    unfold checkTree at h
    have hboth := Bool.and_eq_true_iff.mp h
    have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by
      rw [Nat.pow_succ, Nat.mul_two]
    by_cases hlt : k < lo + 2 ^ d
    · exact checkTree_sound p d lo hboth.1 k hlo hlt
    · have hge : lo + 2 ^ d ≤ k := Nat.le_of_not_lt hlt
      have hhi' : k < (lo + 2 ^ d) + 2 ^ d := by
        rw [Nat.add_assoc, ← hpow]; exact hhi
      exact checkTree_sound p d (lo + 2 ^ d) hboth.2 k hge hhi'

/-- Soundness of all-256-byte check from 16 disjoint 16-byte slices (`0 Classical.choice`). -/
theorem checkAll256_of_slices (p : UInt8 → Bool)
    (h0 : checkTree p 0 4 = true) (h1 : checkTree p 16 4 = true)
    (h2 : checkTree p 32 4 = true) (h3 : checkTree p 48 4 = true)
    (h4 : checkTree p 64 4 = true) (h5 : checkTree p 80 4 = true)
    (h6 : checkTree p 96 4 = true) (h7 : checkTree p 112 4 = true)
    (h8 : checkTree p 128 4 = true) (h9 : checkTree p 144 4 = true)
    (h10 : checkTree p 160 4 = true) (h11 : checkTree p 176 4 = true)
    (h12 : checkTree p 192 4 = true) (h13 : checkTree p 208 4 = true)
    (h14 : checkTree p 224 4 = true) (h15 : checkTree p 240 4 = true) :
    ∀ x : Fin 256, p (UInt8.ofNat x.val) = true := by
  intro x
  have hlt := x.isLt
  by_cases c0 : x.val < 16
  · exact checkTree_sound p 4 0 h0 x.val (Nat.zero_le _) c0
  · by_cases c1 : x.val < 32
    · exact checkTree_sound p 4 16 h1 x.val (Nat.le_of_not_lt c0) c1
    · by_cases c2 : x.val < 48
      · exact checkTree_sound p 4 32 h2 x.val (Nat.le_of_not_lt c1) c2
      · by_cases c3 : x.val < 64
        · exact checkTree_sound p 4 48 h3 x.val (Nat.le_of_not_lt c2) c3
        · by_cases c4 : x.val < 80
          · exact checkTree_sound p 4 64 h4 x.val (Nat.le_of_not_lt c3) c4
          · by_cases c5 : x.val < 96
            · exact checkTree_sound p 4 80 h5 x.val (Nat.le_of_not_lt c4) c5
            · by_cases c6 : x.val < 112
              · exact checkTree_sound p 4 96 h6 x.val (Nat.le_of_not_lt c5) c6
              · by_cases c7 : x.val < 128
                · exact checkTree_sound p 4 112 h7 x.val (Nat.le_of_not_lt c6) c7
                · by_cases c8 : x.val < 144
                  · exact checkTree_sound p 4 128 h8 x.val (Nat.le_of_not_lt c7) c8
                  · by_cases c9 : x.val < 160
                    · exact checkTree_sound p 4 144 h9 x.val (Nat.le_of_not_lt c8) c9
                    · by_cases c10 : x.val < 176
                      · exact checkTree_sound p 4 160 h10 x.val (Nat.le_of_not_lt c9) c10
                      · by_cases c11 : x.val < 192
                        · exact checkTree_sound p 4 176 h11 x.val (Nat.le_of_not_lt c10) c11
                        · by_cases c12 : x.val < 208
                          · exact checkTree_sound p 4 192 h12 x.val (Nat.le_of_not_lt c11) c12
                          · by_cases c13 : x.val < 224
                            · exact checkTree_sound p 4 208 h13 x.val (Nat.le_of_not_lt c12) c13
                            · by_cases c14 : x.val < 240
                              · exact checkTree_sound p 4 224 h14 x.val (Nat.le_of_not_lt c13) c14
                              · exact checkTree_sound p 4 240 h15 x.val (Nat.le_of_not_lt c14) hlt

/-- Helper: lift any decidable predicate verified on `Fin 256` to all `b : UInt8`. -/
private theorem u8_forall_of_fin256 (p : UInt8 → Bool)
    (h : ∀ x : Fin 256, p (UInt8.ofNat x.val) = true) :
    ∀ b : UInt8, p b = true := by
  intro b
  have hb := h ⟨b.toNat, b.toBitVec.isLt⟩
  simpa only [UInt8.ofNat_toNat] using hb

/-- Helper: extracting all 8 bits of `pack8` recovers each boolean bit exactly (all 256 bit-tuples). -/
theorem u8Bit_pack8_all (b0 b1 b2 b3 b4 b5 b6 b7 : Bool) :
    u8Bit (pack8 b0 b1 b2 b3 b4 b5 b6 b7) 0 = b0 ∧
    u8Bit (pack8 b0 b1 b2 b3 b4 b5 b6 b7) 1 = b1 ∧
    u8Bit (pack8 b0 b1 b2 b3 b4 b5 b6 b7) 2 = b2 ∧
    u8Bit (pack8 b0 b1 b2 b3 b4 b5 b6 b7) 3 = b3 ∧
    u8Bit (pack8 b0 b1 b2 b3 b4 b5 b6 b7) 4 = b4 ∧
    u8Bit (pack8 b0 b1 b2 b3 b4 b5 b6 b7) 5 = b5 ∧
    u8Bit (pack8 b0 b1 b2 b3 b4 b5 b6 b7) 6 = b6 ∧
    u8Bit (pack8 b0 b1 b2 b3 b4 b5 b6 b7) 7 = b7 := by
  cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;>
  cases b4 <;> cases b5 <;> cases b6 <;> cases b7 <;> decide

/-- Helper: `pack8` distributes over `u8Xor`. -/
theorem pack8_xor (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Bool) :
    pack8 (a0 ^^ b0) (a1 ^^ b1) (a2 ^^ b2) (a3 ^^ b3)
          (a4 ^^ b4) (a5 ^^ b5) (a6 ^^ b6) (a7 ^^ b7) =
    u8Xor (pack8 a0 a1 a2 a3 a4 a5 a6 a7) (pack8 b0 b1 b2 b3 b4 b5 b6 b7) := by
  have ha := u8Bit_pack8_all a0 a1 a2 a3 a4 a5 a6 a7
  have hb := u8Bit_pack8_all b0 b1 b2 b3 b4 b5 b6 b7
  unfold u8Xor
  rw [ha.1, ha.2.1, ha.2.2.1, ha.2.2.2.1, ha.2.2.2.2.1, ha.2.2.2.2.2.1, ha.2.2.2.2.2.2.1, ha.2.2.2.2.2.2.2]
  rw [hb.1, hb.2.1, hb.2.2.1, hb.2.2.2.1, hb.2.2.2.2.1, hb.2.2.2.2.2.1, hb.2.2.2.2.2.2.1, hb.2.2.2.2.2.2.2]

/-- Helper: 4-bit boolean XOR interchange `(p ^^ q) ^^ (r ^^ s) = (p ^^ r) ^^ (q ^^ s)`. -/
theorem bool_xor_interchange (p q r s : Bool) :
    ((p ^^ q) ^^ (r ^^ s)) = ((p ^^ r) ^^ (q ^^ s)) := by
  cases p <;> cases q <;> cases r <;> cases s <;> rfl

/-- Helper: 8-bit boolean XOR rearranges cleanly under pairwise XOR. -/
theorem bool_xor8_dist (a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Bool) :
    ((a0 ^^ b0) ^^ (a1 ^^ b1) ^^ (a2 ^^ b2) ^^ (a3 ^^ b3) ^^
     (a4 ^^ b4) ^^ (a5 ^^ b5) ^^ (a6 ^^ b6) ^^ (a7 ^^ b7)) =
    ((a0 ^^ a1 ^^ a2 ^^ a3 ^^ a4 ^^ a5 ^^ a6 ^^ a7) ^^
     (b0 ^^ b1 ^^ b2 ^^ b3 ^^ b4 ^^ b5 ^^ b6 ^^ b7)) := by
  rw [bool_xor_interchange a0 b0 a1 b1]
  rw [bool_xor_interchange (a0 ^^ a1) (b0 ^^ b1) a2 b2]
  rw [bool_xor_interchange (a0 ^^ a1 ^^ a2) (b0 ^^ b1 ^^ b2) a3 b3]
  rw [bool_xor_interchange (a0 ^^ a1 ^^ a2 ^^ a3) (b0 ^^ b1 ^^ b2 ^^ b3) a4 b4]
  rw [bool_xor_interchange (a0 ^^ a1 ^^ a2 ^^ a3 ^^ a4) (b0 ^^ b1 ^^ b2 ^^ b3 ^^ b4) a5 b5]
  rw [bool_xor_interchange (a0 ^^ a1 ^^ a2 ^^ a3 ^^ a4 ^^ a5) (b0 ^^ b1 ^^ b2 ^^ b3 ^^ b4 ^^ b5) a6 b6]
  rw [bool_xor_interchange (a0 ^^ a1 ^^ a2 ^^ a3 ^^ a4 ^^ a5 ^^ a6)
                           (b0 ^^ b1 ^^ b2 ^^ b3 ^^ b4 ^^ b5 ^^ b6) a7 b7]

/-- Helper: `u8Bit 0 k = false`. -/
theorem u8Bit_zero (k : Nat) : u8Bit 0 k = false := by
  unfold u8Bit
  simp [Nat.zero_shiftRight]

/-- Helper: `parity8` is strictly linear over `u8Xor`. -/
theorem parity8_xor (a b : UInt8) :
    parity8 (u8Xor a b) = (parity8 a ^^ parity8 b) := by
  have h := u8Bit_pack8_all
    (u8Bit a 0 ^^ u8Bit b 0) (u8Bit a 1 ^^ u8Bit b 1)
    (u8Bit a 2 ^^ u8Bit b 2) (u8Bit a 3 ^^ u8Bit b 3)
    (u8Bit a 4 ^^ u8Bit b 4) (u8Bit a 5 ^^ u8Bit b 5)
    (u8Bit a 6 ^^ u8Bit b 6) (u8Bit a 7 ^^ u8Bit b 7)
  unfold parity8 u8Xor
  rw [h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2]
  exact bool_xor8_dist _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

/-- Helper: `u8And` distributes over `u8Xor`. -/
theorem u8_xor_and_distrib (x y r : UInt8) :
    u8And (u8Xor x y) r = u8Xor (u8And x r) (u8And y r) := by
  have hxy := u8Bit_pack8_all
    (u8Bit x 0 ^^ u8Bit y 0) (u8Bit x 1 ^^ u8Bit y 1)
    (u8Bit x 2 ^^ u8Bit y 2) (u8Bit x 3 ^^ u8Bit y 3)
    (u8Bit x 4 ^^ u8Bit y 4) (u8Bit x 5 ^^ u8Bit y 5)
    (u8Bit x 6 ^^ u8Bit y 6) (u8Bit x 7 ^^ u8Bit y 7)
  have hxr := u8Bit_pack8_all
    (u8Bit x 0 && u8Bit r 0) (u8Bit x 1 && u8Bit r 1)
    (u8Bit x 2 && u8Bit r 2) (u8Bit x 3 && u8Bit r 3)
    (u8Bit x 4 && u8Bit r 4) (u8Bit x 5 && u8Bit r 5)
    (u8Bit x 6 && u8Bit r 6) (u8Bit x 7 && u8Bit r 7)
  have hyr := u8Bit_pack8_all
    (u8Bit y 0 && u8Bit r 0) (u8Bit y 1 && u8Bit r 1)
    (u8Bit y 2 && u8Bit r 2) (u8Bit y 3 && u8Bit r 3)
    (u8Bit y 4 && u8Bit r 4) (u8Bit y 5 && u8Bit r 5)
    (u8Bit y 6 && u8Bit r 6) (u8Bit y 7 && u8Bit r 7)
  have hand : ∀ p q s : Bool, ((p ^^ q) && s) = ((p && s) ^^ (q && s)) := by
    intro p q s; cases p <;> cases q <;> cases s <;> rfl
  unfold u8And u8Xor
  rw [hxy.1, hxy.2.1, hxy.2.2.1, hxy.2.2.2.1, hxy.2.2.2.2.1, hxy.2.2.2.2.2.1, hxy.2.2.2.2.2.2.1, hxy.2.2.2.2.2.2.2]
  rw [hxr.1, hxr.2.1, hxr.2.2.1, hxr.2.2.2.1, hxr.2.2.2.2.1, hxr.2.2.2.2.2.1, hxr.2.2.2.2.2.2.1, hxr.2.2.2.2.2.2.2]
  rw [hyr.1, hyr.2.1, hyr.2.2.1, hyr.2.2.2.1, hyr.2.2.2.2.1, hyr.2.2.2.2.2.1, hyr.2.2.2.2.2.2.1, hyr.2.2.2.2.2.2.2]
  simp only [hand]

/-- Constructive extensionality for `UInt8` from `.toNat` equality (`0 Classical.choice`). -/
private theorem u8_eq_of_toNat_eq {a b : UInt8} (h : a.toNat = b.toNat) : a = b := by
  cases a with | ofBitVec av =>
  cases b with | ofBitVec bv =>
  cases av with | ofFin af =>
  cases bv with | ofFin bf =>
  cases af with | mk an ah =>
  cases bf with | mk bn bh =>
  simp only [UInt8.toNat, BitVec.toNat] at h
  subst h
  rfl

/-- Helper: `pack8` recovers any `UInt8` from its 8 LSB bits across all 256 bytes (`0 Classical.choice`). -/
theorem pack8_u8Bit (b : UInt8) :
    pack8 (u8Bit b 0) (u8Bit b 1) (u8Bit b 2) (u8Bit b 3)
          (u8Bit b 4) (u8Bit b 5) (u8Bit b 6) (u8Bit b 7) = b := by
  let p : UInt8 → Bool := fun x =>
    (pack8 (u8Bit x 0) (u8Bit x 1) (u8Bit x 2) (u8Bit x 3)
           (u8Bit x 4) (u8Bit x 5) (u8Bit x 6) (u8Bit x 7)).toNat == x.toNat
  have hall : ∀ x : Fin 256, p (UInt8.ofNat x.val) = true :=
    checkAll256_of_slices p
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
  exact u8_eq_of_toNat_eq (Nat.eq_of_beq_eq_true (u8_forall_of_fin256 p hall b))

/-- Helper: `parity8 0 = false`. -/
theorem parity8_zero : parity8 0 = false := by
  decide

/-- Helper: `u8And 0 r = 0` for all `r : UInt8`. -/
theorem u8And_zero_left (r : UInt8) : u8And 0 r = 0 := by
  unfold u8And
  simp only [u8Bit_zero, Bool.false_and]
  decide

/-- SC3a (Universal F2-Linearity): For ALL input bytes `x, y : UInt8` and ALL `2^64` matrices
    `A : UInt64`, `gf2p8AffineByte` with `imm8 = 0` is strictly F2-linear (`0 Classical.choice`). -/
theorem gf2p8AffineByte_xor (x y : UInt8) (A : UInt64) :
    gf2p8AffineByte (u8Xor x y) A 0 =
    u8Xor (gf2p8AffineByte x A 0) (gf2p8AffineByte y A 0) := by
  unfold gf2p8AffineByte
  simp only [u8Bit_zero, Bool.xor_false, u8_xor_and_distrib, parity8_xor]
  exact pack8_xor _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

/-- Zero input evaluates to `imm8` for every `2^64` matrix `A : UInt64`. -/
theorem gf2p8AffineByte_zero_x (A : UInt64) (imm8 : UInt8) :
    gf2p8AffineByte 0 A imm8 = imm8 := by
  unfold gf2p8AffineByte
  simp only [u8And_zero_left, parity8_zero, Bool.false_xor]
  exact pack8_u8Bit imm8

/-- Affine translation splits cleanly as `u8Xor (linear(x, A)) imm8` for all `x, A, imm8`. -/
theorem gf2p8AffineByte_imm8_split (x : UInt8) (A : UInt64) (imm8 : UInt8) :
    gf2p8AffineByte x A imm8 = u8Xor (gf2p8AffineByte x A 0) imm8 := by
  unfold gf2p8AffineByte
  simp only [u8Bit_zero, Bool.xor_false]
  rw [pack8_xor, pack8_u8Bit]

/-- `gf256Inv 0 = 0` (exact FIPS-197 convention). -/
theorem gf256Inv_zero : gf256Inv 0 = 0 := by
  decide

/-- Exhaustive `GF(2^8)` inverse correctness across all 255 nonzero bytes (`0 Classical.choice`). -/
theorem gf256_mul_inv_all_nonzero :
    ∀ x : Fin 256, x.val ≠ 0 →
      gf256Mul (UInt8.ofNat x.val) (gf256Inv (UInt8.ofNat x.val)) = 1 := by
  let p : UInt8 → Bool := fun b => b.toNat == 0 || (gf256Mul b (gf256Inv b)).toNat == 1
  have hall : ∀ x : Fin 256, p (UInt8.ofNat x.val) = true :=
    checkAll256_of_slices p
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
  intro x hne
  have hx := hall x
  have hdisj := Bool.or_eq_true_iff.mp hx
  cases hdisj with
  | inl hzero =>
    have hv : (UInt8.ofNat x.val).toNat = 0 := Nat.eq_of_beq_eq_true hzero
    have hto : (UInt8.ofNat x.val).toNat = x.val % 256 := rfl
    have hmod : x.val % 256 = x.val := Nat.mod_eq_of_lt x.isLt
    rw [hto, hmod] at hv
    exact absurd hv hne
  | inr hone =>
    exact u8_eq_of_toNat_eq (Nat.eq_of_beq_eq_true hone)

/-- SC3b (Affine Part): Zen 5 `gf2p8AffineByte b AES_MAT_ZEN5 0x63` equals FIPS-197 Section 5.1.1
    affine transform across all 256 bytes `b` (`0 Classical.choice`). -/
theorem zen5_gfni_affine_eq_fips197_all256 :
    ∀ x : Fin 256,
      gf2p8AffineByte (UInt8.ofNat x.val) AES_MAT_ZEN5 AES_IMM8 =
      fips197AffineSpec (UInt8.ofNat x.val) := by
  let p : UInt8 → Bool := fun b =>
    (gf2p8AffineByte b AES_MAT_ZEN5 AES_IMM8).toNat == (fips197AffineSpec b).toNat
  have hall : ∀ x : Fin 256, p (UInt8.ofNat x.val) = true :=
    checkAll256_of_slices p
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
  intro x
  exact u8_eq_of_toNat_eq (Nat.eq_of_beq_eq_true (hall x))

/-- SC3b (Exhaustive 256-Byte FIPS-197 Equivalence): Zen 5 `vgf2p8affineinvqb(x, AES_MAT_ZEN5, 0x63)`
    matches the FIPS-197 AES S-box across all 256 bytes bit-for-bit. -/
theorem zen5_gfni_eq_fips197_all256 :
    ∀ x : Fin 256,
      vgf2p8AffineInvByte (UInt8.ofNat x.val) AES_MAT_ZEN5 AES_IMM8 =
      fips197SboxSpec (UInt8.ofNat x.val) := by
  intro x
  unfold vgf2p8AffineInvByte fips197SboxSpec
  have h := zen5_gfni_affine_eq_fips197_all256
    ⟨(gf256Inv (UInt8.ofNat x.val)).toNat, (gf256Inv (UInt8.ofNat x.val)).toBitVec.isLt⟩
  simpa only [UInt8.ofNat_toNat] using h

/-- Canonical FIPS-197 anchor vectors verified directly on Zen 5 GFNI semantics. -/
theorem zen5_gfni_fips197_anchors :
    vgf2p8AffineInvByte 0x00 AES_MAT_ZEN5 AES_IMM8 = 0x63 ∧
    vgf2p8AffineInvByte 0x01 AES_MAT_ZEN5 AES_IMM8 = 0x7C ∧
    vgf2p8AffineInvByte 0x53 AES_MAT_ZEN5 AES_IMM8 = 0xED ∧
    gf2p8AffineByte 0xCA AES_MAT_ZEN5 AES_IMM8 = 0xED := by
  decide

/-- BUG3 Refutation: Naive LSB-row-first `0xF87C3E1F8FC7E3F1` silently agrees on `0x00` and `0xFF`,
    yet corrupts `0xD7` (`0x44 != 0x87`). -/
theorem bug3_reversed_agrees_00_FF_corrupts_D7 :
    gf2p8AffineByte 0x00 AES_MAT_BUG3_REVERSED AES_IMM8 = gf2p8AffineByte 0x00 AES_MAT_ZEN5 AES_IMM8 ∧
    gf2p8AffineByte 0xFF AES_MAT_BUG3_REVERSED AES_IMM8 = gf2p8AffineByte 0xFF AES_MAT_ZEN5 AES_IMM8 ∧
    gf2p8AffineByte 0xD7 AES_MAT_ZEN5 AES_IMM8 = 0x87 ∧
    gf2p8AffineByte 0xD7 AES_MAT_BUG3_REVERSED AES_IMM8 = 0x44 ∧
    gf2p8AffineByte 0xD7 AES_MAT_BUG3_REVERSED AES_IMM8 ≠ gf2p8AffineByte 0xD7 AES_MAT_ZEN5 AES_IMM8 := by
  decide

/-! ### Fixsliced AES-128 Round-Frame Permutation Algebra (`arXiv:2612.05755`) -/

/-- Constructive index helper: `c < 4` and `r < 4` implies `c * 4 + r < 16`. -/
private theorem col4_row4_lt16 {c r : Nat} (hc : c < 4) (hr : r < 4) : c * 4 + r < 16 := by
  have h1 : c * 4 + r < c * 4 + 4 := Nat.add_lt_add_left hr (c * 4)
  have h2 : c * 4 + 4 = (c + 1) * 4 := by rw [Nat.succ_mul]
  have h3 : (c + 1) * 4 ≤ 4 * 4 := Nat.mul_le_mul_right 4 hc
  exact Nat.lt_of_lt_of_le (h2 ▸ h1) h3

/-- Standard AES 4x4 state `ShiftRows` index map (column-major `col * 4 + row`). -/
def shiftRowsIdx (i : Fin 16) : Fin 16 :=
  let col := i.val / 4
  let row := i.val % 4
  let srcCol := (col + row) % 4
  ⟨srcCol * 4 + row, col4_row4_lt16 (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))⟩

/-- Inverse `InvShiftRows` index map. -/
def invShiftRowsIdx (i : Fin 16) : Fin 16 :=
  let col := i.val / 4
  let row := i.val % 4
  let srcCol := (col + 4 - row) % 4
  ⟨srcCol * 4 + row, col4_row4_lt16 (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))⟩

/-- Apply `ShiftRows` `k` times (`k mod 4`) for Fixsliced round-frame `k : Fin 4`. -/
def fixsliceFrameIdx (r : Fin 4) (i : Fin 16) : Fin 16 :=
  let col := i.val / 4
  let row := i.val % 4
  let srcCol := (col + r.val * row) % 4
  ⟨srcCol * 4 + row, col4_row4_lt16 (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))⟩

/-- Inverse Fixsliced frame permutation for frame `r : Fin 4`. -/
def unfixsliceFrameIdx (r : Fin 4) (i : Fin 16) : Fin 16 :=
  let col := i.val / 4
  let row := i.val % 4
  let srcCol := (col + (4 - r.val) * row) % 4
  ⟨srcCol * 4 + row, col4_row4_lt16 (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))⟩

/-- Permute a 16-byte AES state by index map `f`. -/
def permState (f : Fin 16 → Fin 16) (s : Fin 16 → UInt8) : Fin 16 → UInt8 :=
  fun i => s (f i)

/-- Bytewise AES SubBytes over a 16-byte state using Zen 5 GFNI S-box. -/
def subBytesState (s : Fin 16 → UInt8) : Fin 16 → UInt8 :=
  fun i => vgf2p8AffineInvByte (s i) AES_MAT_ZEN5 AES_IMM8

/-- Index-level roundtrip of Fixsliced frame permutation across all 4 frames and 16 state bytes. -/
theorem fixslice_frame_idx_roundtrip :
    ∀ (r : Fin 4) (i : Fin 16), fixsliceFrameIdx r (unfixsliceFrameIdx r i) = i := by
  decide

/-- Index-level period-4 identity for AES `ShiftRows`. -/
theorem shiftRowsIdx_period4 :
    ∀ (i : Fin 16), shiftRowsIdx (shiftRowsIdx (shiftRowsIdx (shiftRowsIdx i))) = i := by
  decide

/-- Fixsliced round-frame permutation is exactly invertible for all 4 frames `r in Fin 4`. -/
theorem fixslice_frame_roundtrip (r : Fin 4) (s : Fin 16 → UInt8) (i : Fin 16) :
    permState (unfixsliceFrameIdx r) (permState (fixsliceFrameIdx r) s) i = s i := by
  unfold permState
  rw [fixslice_frame_idx_roundtrip]

/-- Bytewise `SubBytes` commutes universally with every Fixsliced round-frame permutation. -/
theorem fixslice_subbytes_commutes (r : Fin 4) (s : Fin 16 → UInt8) (i : Fin 16) :
    subBytesState (permState (fixsliceFrameIdx r) s) i =
    permState (fixsliceFrameIdx r) (subBytesState s) i := by
  rfl

/-- Applying `ShiftRows` four times returns identically to frame 0 (period-4 Fixslicing cycle). -/
theorem fixslice_shiftRows_period4 (s : Fin 16 → UInt8) (i : Fin 16) :
    permState shiftRowsIdx (permState shiftRowsIdx
      (permState shiftRowsIdx (permState shiftRowsIdx s))) i = s i := by
  unfold permState
  rw [shiftRowsIdx_period4]

/-! ### `lattice-simd` Hexacode H6 & Curtis MOG Golay G24 GFNI Sanity Theorems -/

/-- Hexacode `H6 [6,3,4]` GFNI matrix constants from `lattice-simd/gfni_leech_tables.hpp`. -/
def GFNI_H6_PARITY : UInt64 := 0x293E263B1A2F0000
def GFNI_H6_LO : UInt64 := 0x010204081020293E
def GFNI_H6_HI : UInt64 := 0x263B1A2F00000000

/-- Count nonzero `F4` symbols (2-bit pairs) in a 12-bit Hexacode codeword `(lo, hi)`. -/
def f4Weight6 (lo hi : UInt8) : Nat :=
  (if lo.toNat % 4 != 0 then 1 else 0) +
  (if (lo.toNat / 4) % 4 != 0 then 1 else 0) +
  (if (lo.toNat / 16) % 4 != 0 then 1 else 0) +
  (if (lo.toNat / 64) % 4 != 0 then 1 else 0) +
  (if hi.toNat % 4 != 0 then 1 else 0) +
  (if (hi.toNat / 4) % 4 != 0 then 1 else 0)

/-- Verify all 64 Hexacode inputs (`0..63`) match `GFNI_H6_PARITY` and satisfy minimum distance `>= 4`. -/
def checkAll64H6 : Bool :=
  checkTree (fun m =>
    let par := gf2p8AffineByte m GFNI_H6_PARITY 0
    let lo := gf2p8AffineByte m GFNI_H6_LO 0
    let hi := gf2p8AffineByte m GFNI_H6_HI 0
    let okSys := (lo.toNat % 64) == m.toNat
    let okParLo := (lo.toNat / 64) == (par.toNat % 4)
    let okParHi := (hi.toNat % 16) == ((par.toNat / 4) % 16)
    let okDist := (m.toNat == 0) || decide (f4Weight6 lo hi ≥ 4)
    okSys && okParLo && okParHi && okDist) 0 6

/-- `lattice-simd` Hexacode `H6` GFNI constants are algebraically consistent and achieve `[6,3,4]` distance 4. -/
theorem hexacode_gfni_sanity_all64 : checkAll64H6 = true := by
  decide

/-- Curtis MOG Golay `G24` encoder (`GFNI_G24_ENC`), parity (`GFNI_G24_PARITY` = `P^T`),
    syndrome (`GFNI_G24_H1`), and dual (`GFNI_G24_P_DUAL` = `P`). -/
def g24Encode (mLo mHi : UInt8) : UInt8 × UInt8 × UInt8 :=
  let c0 := u8Xor (gf2p8AffineByte mLo 0x010204081020407F 0) (gf2p8AffineByte mHi 0x0000000000000000 0)
  let c1 := u8Xor (gf2p8AffineByte mLo 0x8000008F0063B5D9 0) (gf2p8AffineByte mHi 0x0001020304070506 0)
  let c2 := u8Xor (gf2p8AffineByte mLo 0x0036D3EA9E782DC4 0) (gf2p8AffineByte mHi 0x080B090A0C0D0E0F 0)
  (c0, c1, c2)

def g24Parity (mLo mHi : UInt8) : UInt8 × UInt8 :=
  let pLo := u8Xor (gf2p8AffineByte mLo 0x7F8F63B5D936D3EA 0) (gf2p8AffineByte mHi 0x00030705060B090A 0)
  let pHi := u8Xor (gf2p8AffineByte mLo 0x9E782DC400000000 0) (gf2p8AffineByte mHi 0x0C0D0E0F00000000 0)
  (pLo, pHi)

def g24Syndrome (c0 c1 c2 : UInt8) : UInt8 × UInt8 :=
  let sLo := u8Xor (u8Xor (gf2p8AffineByte c0 0xFF0F63355936536A 0)
                          (gf2p8AffineByte c1 0x000F365395060305 0))
                   (gf2p8AffineByte c2 0x0000000000030509 0)
  let sHi := u8Xor (u8Xor (gf2p8AffineByte c0 0x1E782D4400000000 0)
                          (gf2p8AffineByte c1 0x1112141700000000 0))
                   (gf2p8AffineByte c2 0x1121418100000000 0)
  (sLo, sHi)

def g24PDual (sLo sHi : UInt8) : UInt8 × UInt8 :=
  let dLo := u8Xor (gf2p8AffineByte sLo 0x5FE72B9379ADD5DA 0) (gf2p8AffineByte sHi 0x04010D0703060A09 0)
  let dHi := u8Xor (gf2p8AffineByte sLo 0x6EB61CE000000000 0) (gf2p8AffineByte sHi 0x0A0C0F0F00000000 0)
  (dLo, dHi)

/-- Verify all 12 basis vectors of `G24` yield zero syndrome (`H1 * G_enc = 0`) and exact
    self-dual orthogonality `P * P^T = I` and `P^T * P = I` (which extends to all 4,096
    Golay codewords by universal F2-linearity `SC3a`). -/
def checkG24Basis : Bool :=
  let basis : List (UInt8 × UInt8) :=
    [(0x01, 0), (0x02, 0), (0x04, 0), (0x08, 0),
     (0x10, 0), (0x20, 0), (0x40, 0), (0x80, 0),
     (0, 0x01), (0, 0x02), (0, 0x04), (0, 0x08)]
  basis.all fun (mLo, mHi) =>
    let (c0, c1, c2) := g24Encode mLo mHi
    let (sLo, sHi) := g24Syndrome c0 c1 c2
    let (ptLo, ptHi) := g24Parity mLo mHi
    let (pptLo, pptHi) := g24PDual ptLo ptHi
    let (pLo, pHi) := g24PDual mLo mHi
    let (ptpLo, ptpHi) := g24Parity pLo pHi
    sLo.toNat == 0 && sHi.toNat == 0 && pptLo.toNat == mLo.toNat && pptHi.toNat == mHi.toNat && ptpLo.toNat == mLo.toNat && ptpHi.toNat == mHi.toNat

/-- `lattice-simd` Curtis MOG Golay `G24` GFNI encoder/parity/syndrome/dual matrices pass exact
    zero-syndrome and self-dual orthogonality (`P * P^T = P^T * P = I`) across all 12 basis vectors. -/
theorem golay_g24_gfni_basis_sanity : checkG24Basis = true := by
  decide

end SIMDCert
