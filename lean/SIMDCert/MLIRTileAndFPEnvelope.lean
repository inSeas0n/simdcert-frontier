/-
SIMDCert — Module 5: MLIRTileAndFPEnvelope (SC4a, SC4b + BUG4a, BUG4b)
MLIR CPU register-tile clamped transfer bounds safety, overflow-free int64 stride
arithmetic, exact binary32 (`p = 24`) ±2^24 binade reassociation & RNE/RTN separation,
and constructive BUG4a/BUG4b refutations.
Pure Init Lean 4.37.0 (zero Mathlib, zero Classical.choice).
-/
import SIMDCert.ParamVecIR

namespace SIMDCert

/-- Signed 64-bit maximum (`2^63 - 1`). -/
def INT64_MAX : Nat := 9223372036854775807

/-- Exact IEEE-754 `float32` integer precision threshold `2^24 = 16,777,216`. -/
def FP32_EXACT_INT_MAX : Nat := 16777216

/-- Clamped MLIR register-tile active length `min(tm, M - tileI)`. -/
def clampedTileLen (m tileI tm : Nat) : Nat :=
  min tm (m - tileI)

/-- Bounds-safety predicate for a register-tile row/column access `tileI + r < M`. -/
def tileAccessValid (m tileI r : Nat) : Prop :=
  tileI + r < m

/-- SC4a (Clamped Tile Bounds): Every lane `r < clampedTileLen M tileI tm` with `tileI < M`
    stays strictly within `[0, M)`. -/
theorem clampedTile_in_bounds (m tileI tm r : Nat)
    (htile : tileI < m) (hr : r < clampedTileLen m tileI tm) :
    tileAccessValid m tileI r := by
  have hr_sub : r < m - tileI := Nat.lt_of_lt_of_le hr (Nat.min_le_right tm (m - tileI))
  have hsum : tileI + r < tileI + (m - tileI) := Nat.add_lt_add_left hr_sub tileI
  rw [Nat.add_sub_of_le (Nat.le_of_lt htile)] at hsum
  exact hsum

/-- Clamped tile length never exceeds the register tile size `tm`. -/
theorem clampedTile_le_tm (m tileI tm : Nat) :
    clampedTileLen m tileI tm ≤ tm :=
  Nat.min_le_left tm (m - tileI)

/-- On interior tiles (`tileI + tm <= M`), the clamped length equals the full tile `tm`. -/
theorem clampedTile_interior_full (m tileI tm : Nat) (h : tileI + tm ≤ m) :
    clampedTileLen m tileI tm = tm := by
  have hle : tm ≤ m - tileI := Nat.le_sub_of_add_le' h
  exact Nat.min_eq_left hle

/-- On boundary tail tiles (`tileI < M < tileI + tm`), the clamped length is exactly `M - tileI`. -/
theorem clampedTile_tail_exact (m tileI tm : Nat) (_hlt : tileI < m) (hgt : m < tileI + tm) :
    clampedTileLen m tileI tm = m - tileI := by
  have hle : m - tileI ≤ tm := Nat.sub_le_of_le_add (Nat.add_comm tileI tm ▸ Nat.le_of_lt hgt)
  exact Nat.min_eq_right hle

/-- SC4a (Overflow-Free int64 Strides): Under `i < M`, `j < N <= stride`, and `M * stride <= INT64_MAX`,
    the linear buffer offset `i * stride + j` is strictly below `INT64_MAX`. -/
theorem stride_offset_no_int64_overflow (i j m n stride : Nat)
    (hi : i < m) (hj : j < n) (hsn : n ≤ stride) (hprod : m * stride ≤ INT64_MAX) :
    i * stride + j < INT64_MAX := by
  have hj_lt : j < stride := Nat.lt_of_lt_of_le hj hsn
  have hstep : i * stride + j < (i + 1) * stride := by
    rw [Nat.succ_mul]
    exact Nat.add_lt_add_left hj_lt (i * stride)
  have hle : (i + 1) * stride ≤ m * stride := Nat.mul_le_mul_right stride hi
  exact Nat.lt_of_lt_of_le hstep (Nat.le_trans hle hprod)

/-- BUG4a Refutation: Unclamped register-tile write at `M = 17, tileI = 16, r = 1`
    accesses out-of-bounds index `17 >= 17`. -/
theorem bug4a_unclamped_tile_oob :
    ¬ tileAccessValid 17 16 1 := by
  unfold tileAccessValid
  decide

/-! ### Exact IEEE-754 `binary32` (`p = 24`) Binade & Rounding Envelope (`SC4b` + `BUG4b`) -/

/-- Exact IEEE-754 `float32` round-to-nearest-even (`RNE`) for non-negative integers in `[0, 2^25)`.
    In binade `[0, 2^24]`, ULP = 1 (exact).
    In binade `[2^24, 2^25)`, ULP = 2: odd integers are exact ties between adjacent even
    representables and round to the nearest multiple of 4 (ties-to-even). -/
def fp32RoundNatRNE (n : Nat) : Nat :=
  if n ≤ FP32_EXACT_INT_MAX then n
  else
    let rem := n % 2
    if rem = 0 then n
    else
      if ((n - 1) / 2) % 2 = 0 then n - 1 else n + 1

/-- Exact IEEE-754 `float32` addition under `RNE` for non-negative integer summands whose sum `< 2^25`. -/
def fp32AddNatRNE (a b : Nat) : Nat :=
  fp32RoundNatRNE (a + b)

/-- Exact IEEE-754 `float32` `RNE` rounding of half-integer `k + 0.5` (`k < 2^24`, ULP = 1). -/
def fp32RoundHalfRNE (k : Nat) : Nat :=
  if k % 2 = 0 then k else k + 1

/-- Exact IEEE-754 `float32` `RTN` (round toward -infinity) of half-integer `k + 0.5` (`k < 2^24`). -/
def fp32RoundHalfRTN (k : Nat) : Nat :=
  k

/-- Every non-negative integer `<= 2^24` is represented with zero rounding error in binary32. -/
theorem fp32_exact_int_up_to_2_24 (n : Nat) (hn : n ≤ FP32_EXACT_INT_MAX) :
    fp32RoundNatRNE n = n := by
  unfold fp32RoundNatRNE
  simp [hn]

/-- SC4b / BUG4b (Reassociation Failure at `2^24`): In IEEE-754 `float32` `RNE`,
    `(2^24 + 1) + 1 = 2^24` whereas `2^24 + (1 + 1) = 2^24 + 2`. -/
theorem fp32_reassoc_fails_at_2_24 :
    fp32AddNatRNE (fp32AddNatRNE FP32_EXACT_INT_MAX 1) 1 = FP32_EXACT_INT_MAX ∧
    fp32AddNatRNE FP32_EXACT_INT_MAX (fp32AddNatRNE 1 1) = FP32_EXACT_INT_MAX + 2 ∧
    fp32AddNatRNE (fp32AddNatRNE FP32_EXACT_INT_MAX 1) 1 ≠
      fp32AddNatRNE FP32_EXACT_INT_MAX (fp32AddNatRNE 1 1) := by
  decide

/-- SC4b / BUG4b (RNE vs RTN Binade Asymmetry): At `2^24 - 0.5` (`k = 2^24 - 1`),
    `RNE(2^24 - 0.5) = 2^24` while `RTN(2^24 - 0.5) = 2^24 - 1`. -/
theorem fp32_rne_ne_rtn_at_binade_half :
    fp32RoundHalfRNE (FP32_EXACT_INT_MAX - 1) = FP32_EXACT_INT_MAX ∧
    fp32RoundHalfRTN (FP32_EXACT_INT_MAX - 1) = FP32_EXACT_INT_MAX - 1 ∧
    fp32RoundHalfRNE (FP32_EXACT_INT_MAX - 1) ≠ fp32RoundHalfRTN (FP32_EXACT_INT_MAX - 1) := by
  decide

/-- Binary reduction tree over abstract element type `α` for order-preserving equivalence. -/
inductive RedTree (α : Type) where
  | leaf (v : α)
  | node (l r : RedTree α)
  deriving Repr, DecidableEq

/-- Evaluate a reduction tree with a fixed binary operation `op` (non-associative allowed!). -/
def RedTree.eval {α : Type} (op : α → α → α) : RedTree α → α
  | .leaf v => v
  | .node l r => op (l.eval op) (r.eval op)

/-- SC4b (Order-Preserving Equivalence): Any two identical-structure reduction trees with pointwise
    equal leaves evaluate bit-identically under ANY (even non-associative FP32) operator `op`. -/
theorem redTree_order_preserving_equiv {α : Type} (op : α → α → α)
    (t1 t2 : RedTree α) (h : t1 = t2) :
    t1.eval op = t2.eval op := by
  subst h
  rfl

end SIMDCert
