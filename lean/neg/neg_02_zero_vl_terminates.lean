/-
Negative Control 02: Claiming VL = 0 strictly decreases remaining length `rem' < rem`.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_02_zero_vl_terminates (rem : Nat) (hrem : rem > 0) :
    (SIMDCert.evalStripMineStep 0 rem 0).2.1 < rem := by
  simp only [SIMDCert.evalStripMineStep, SIMDCert.stepVl]
  omega
