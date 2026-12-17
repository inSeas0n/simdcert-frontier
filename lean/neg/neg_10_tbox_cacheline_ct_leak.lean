/-
Negative Control 10 (BUG5): Claiming secret-indexed T-box cache-line lookup satisfies constant-time non-interference.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_10_tbox_cacheline_ct_leak :
    SIMDCert.evalProgObs [.tboxSecretLookup 0 0] 0 (fun _ => 0xFD) =
    SIMDCert.evalProgObs [.tboxSecretLookup 0 0] 0 (fun _ => 0x02) := by
  decide
