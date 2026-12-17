/-
Negative Control 04: Claiming wrapping truncation equals signed saturating narrow at `x = 40000`.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_04_wrapping_narrow_sat :
    SIMDCert.wrapNarrowI32ToI16 40000 = SIMDCert.satNarrowI32ToI16 40000 := by
  decide
