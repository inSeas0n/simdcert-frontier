/-
SIMDCert — Module 2: VLAStripMineSoundness (SC1 + BUG1)
Universal parametric VLA strip-mining termination, in-bounds coverage,
masked tail-zero reduction equivalence to scalar fold, tail-undisturbed lane
preservation, and constructive BUG1 unmasked-tail leak refutation.
Pure Init Lean 4.37.0 (zero Mathlib, zero Classical.choice).
-/
import SIMDCert.ParamVecIR

namespace SIMDCert

/-- Active-lane `maskz` element read: returns `vals (pos + j)` if `j < vl`, else `0`. -/
def maskzLane (vals : Nat → Int) (pos vl j : Nat) : Int :=
  if j < vl then vals (pos + j) else 0

/-- Tail-undisturbed (`tu`) lane merge: writes `newVal` for `j < vl`, preserves `oldDst` for `j >= vl`. -/
def tailUndisturbedLane (oldDst newVals : Nat → Int) (pos vl j : Nat) : Int :=
  if j < vl then newVals (pos + j) else oldDst j

/-- Unmasked lane read (models BUG1: reads arbitrary memory/garbage at `j >= vl`). -/
def unmaskedLane (vals : Nat → Int) (pos j : Nat) : Int :=
  vals (pos + j)

/-- Sum of `k` lanes of a `maskz` vector register starting at `pos` with active length `vl`. -/
def maskzVecSum (vals : Nat → Int) (pos vl : Nat) : Nat → Int
  | 0 => 0
  | k + 1 => maskzVecSum vals pos vl k + maskzLane vals pos vl k

/-- Sum of `k` lanes of an unmasked vector register (BUG1 model). -/
def unmaskedVecSum (vals : Nat → Int) (pos : Nat) : Nat → Int
  | 0 => 0
  | k + 1 => unmaskedVecSum vals pos k + unmaskedLane vals pos k

/-- Fuel-indexed strip-mine reduction using `maskz` zero-merge on every iteration. -/
def stripMineReduceFuel (vals : Nat → Int) (pos rem vlMax : Nat) : Nat → Int
  | 0 => 0
  | fuel + 1 =>
    if rem = 0 then 0
    else
      let vl := stepVl rem vlMax
      maskzVecSum vals pos vl vlMax + stripMineReduceFuel vals (pos + vl) (rem - vl) vlMax fuel

/-- Canonical parametric VLA strip-mine reduction over `vals[0 .. n)` with width `vlMax`. -/
def stripMineReduce (vals : Nat → Int) (n vlMax : Nat) : Int :=
  stripMineReduceFuel vals 0 n vlMax n

/-- Effective vector length is strictly positive whenever `rem > 0` and `vlMax >= 1`. -/
theorem stepVl_pos (rem vlMax : Nat) (hrem : rem > 0) (hvl : vlMax ≥ 1) :
    stepVl rem vlMax > 0 :=
  Nat.lt_min.mpr ⟨hrem, hvl⟩

/-- Effective vector length never exceeds remaining elements. -/
theorem stepVl_le_rem (rem vlMax : Nat) :
    stepVl rem vlMax ≤ rem :=
  Nat.min_le_left rem vlMax

/-- Effective vector length never exceeds hardware `vlMax`. -/
theorem stepVl_le_vlMax (rem vlMax : Nat) :
    stepVl rem vlMax ≤ vlMax :=
  Nat.min_le_right rem vlMax

/-- SC1 (Termination): Every strip-mine iteration with `rem > 0` and `vlMax >= 1` strictly decreases `rem`. -/
theorem stripMine_terminates (pos rem vlMax : Nat) (hrem : rem > 0) (hvl : vlMax ≥ 1) :
    (evalStripMineStep pos rem vlMax).2.1 < rem :=
  Nat.sub_lt hrem (stepVl_pos rem vlMax hrem hvl)

/-- SC1 (Bounds & Invariant): Strip-mining preserves `pos + rem = n` and keeps `pos' <= n`. -/
theorem stripMine_in_bounds (pos rem n vlMax : Nat) (hinv : pos + rem = n) :
    let st := evalStripMineStep pos rem vlMax
    st.1 + st.2.1 = n ∧ st.1 ≤ n ∧ pos + st.2.2 ≤ n := by
  have hle : stepVl rem vlMax ≤ rem := stepVl_le_rem rem vlMax
  have hsum : (pos + stepVl rem vlMax) + (rem - stepVl rem vlMax) = n := by
    rw [Nat.add_assoc, Nat.add_sub_of_le hle, hinv]
  have hposle : pos + stepVl rem vlMax ≤ n := by
    rw [← hinv]
    exact Nat.add_le_add_left hle pos
  exact ⟨hsum, hposle, hposle⟩

/-- Active lane `j < vl` under `maskz` reads `vals (pos + j)`. -/
theorem maskzLane_active (vals : Nat → Int) (pos vl j : Nat) (hj : j < vl) :
    maskzLane vals pos vl j = vals (pos + j) := by
  unfold maskzLane
  simp [hj]

/-- Inactive lane `j >= vl` under `maskz` evaluates strictly to `0`. -/
theorem maskzLane_inactive (vals : Nat → Int) (pos vl j : Nat) (hj : vl ≤ j) :
    maskzLane vals pos vl j = 0 := by
  unfold maskzLane
  have hnot : ¬ j < vl := Nat.not_lt.mpr hj
  simp [hnot]

/-- Tail-undisturbed policy preserves every inactive lane `j >= vl` bit-for-bit. -/
theorem tailUndisturbed_preserves_inactive (oldDst newVals : Nat → Int) (pos vl j : Nat)
    (hj : vl ≤ j) :
    tailUndisturbedLane oldDst newVals pos vl j = oldDst j := by
  unfold tailUndisturbedLane
  have hnot : ¬ j < vl := Nat.not_lt.mpr hj
  simp [hnot]

/-- Helper: `maskzVecSum` over `k` lanes equals `scalarRangeSum` over `min k vl` active lanes. -/
theorem maskzVecSum_eq_scalarRange (vals : Nat → Int) (pos vl : Nat) :
    ∀ k : Nat, maskzVecSum vals pos vl k = scalarRangeSum vals pos (min k vl)
  | 0 => by
    simp [maskzVecSum, scalarRangeSum]
  | k + 1 => by
    unfold maskzVecSum
    rw [maskzVecSum_eq_scalarRange vals pos vl k]
    by_cases h : k < vl
    · have hmin1 : min k vl = k := Nat.min_eq_left (Nat.le_of_lt h)
      have hmin2 : min (k + 1) vl = k + 1 := Nat.min_eq_left h
      rw [hmin1, hmin2, maskzLane_active vals pos vl k h]
      rfl
    · have hge : vl ≤ k := Nat.not_lt.mp h
      have hmin1 : min k vl = vl := Nat.min_eq_right hge
      have hmin2 : min (k + 1) vl = vl := Nat.min_eq_right (Nat.le_succ_of_le hge)
      rw [hmin1, hmin2, maskzLane_inactive vals pos vl k hge, Int.add_zero]

/-- Helper: contiguous scalar range sum splits additively at any prefix length `a`. -/
theorem scalarRangeSum_split (vals : Nat → Int) (pos a : Nat) :
    ∀ b : Nat, scalarRangeSum vals pos (a + b) =
      scalarRangeSum vals pos a + scalarRangeSum vals (pos + a) b
  | 0 => by
    simp [scalarRangeSum]
  | b + 1 => by
    have hadd : a + (b + 1) = (a + b) + 1 := Nat.add_assoc a b 1
    rw [hadd]
    change scalarRangeSum vals pos (a + b) + vals (pos + (a + b)) =
      scalarRangeSum vals pos a + (scalarRangeSum vals (pos + a) b + vals (pos + a + b))
    rw [scalarRangeSum_split vals pos a b, Int.add_assoc, Nat.add_assoc]

/-- Helper: fuel-indexed strip-mine reduction equals `scalarRangeSum` whenever `rem <= fuel` and `vlMax >= 1`. -/
theorem stripMineReduceFuel_eq_scalarRange (vals : Nat → Int) (vlMax : Nat) (hvl : vlMax ≥ 1) :
    ∀ fuel pos rem : Nat, rem ≤ fuel →
      stripMineReduceFuel vals pos rem vlMax fuel = scalarRangeSum vals pos rem
  | 0, pos, rem, hle => by
    have hrem0 : rem = 0 := Nat.eq_zero_of_le_zero hle
    subst hrem0
    rfl
  | fuel + 1, pos, rem, hle => by
    unfold stripMineReduceFuel
    by_cases h0 : rem = 0
    · subst h0
      simp [scalarRangeSum]
    · simp only [h0, ↓reduceIte]
      have hrem_pos : rem > 0 := Nat.pos_of_ne_zero h0
      have hvl_pos : stepVl rem vlMax > 0 := stepVl_pos rem vlMax hrem_pos hvl
      have hvl_le_rem : stepVl rem vlMax ≤ rem := stepVl_le_rem rem vlMax
      have hvl_le_max : stepVl rem vlMax ≤ vlMax := stepVl_le_vlMax rem vlMax
      have hrem_lt : rem - stepVl rem vlMax < rem := Nat.sub_lt hrem_pos hvl_pos
      have hrem_next : rem - stepVl rem vlMax ≤ fuel :=
        Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hrem_lt hle)
      rw [maskzVecSum_eq_scalarRange vals pos (stepVl rem vlMax) vlMax]
      rw [Nat.min_eq_right hvl_le_max]
      rw [stripMineReduceFuel_eq_scalarRange vals vlMax hvl fuel (pos + stepVl rem vlMax)
        (rem - stepVl rem vlMax) hrem_next]
      rw [← scalarRangeSum_split vals pos (stepVl rem vlMax) (rem - stepVl rem vlMax)]
      rw [Nat.add_sub_of_le hvl_le_rem]

/-- SC1 (Universal Soundness): For ALL `n >= 0`, ALL `vlMax >= 1`, and ALL input arrays `vals`,
    masked VLA strip-mining computes the exact scalar reference sum. -/
theorem stripMineReduce_eq_scalarSum (vals : Nat → Int) (n vlMax : Nat) (hvl : vlMax ≥ 1) :
    stripMineReduce vals n vlMax = scalarRangeSum vals 0 n :=
  stripMineReduceFuel_eq_scalarRange vals vlMax hvl n 0 n (Nat.le_refl n)

/-- BUG1 Refutation: Unmasked tail reduction at `N = 1, VL = 16` leaks garbage inactive lane `1`,
    breaking equivalence with the scalar reference sum. -/
theorem bug1_unmasked_tail_refutation :
    ∃ (vals : Nat → Int), unmaskedVecSum vals 0 16 ≠ scalarRangeSum vals 0 1 := by
  refine ⟨fun i => if i = 0 then 7 else if i = 1 then 1 else 0, ?_⟩
  decide

end SIMDCert
