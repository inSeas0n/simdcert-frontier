/-
Negative Control 01 (BUG1): Claiming unmasked partial tail preserves exact reduction sum.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_01_unmasked_tail_leak :
    SIMDCert.unmaskedVecSum (fun i => if i = 0 then 7 else if i = 1 then 1 else 0) 0 16 =
    SIMDCert.scalarRangeSum (fun i => if i = 0 then 7 else if i = 1 then 1 else 0) 0 1 := by
  decide
