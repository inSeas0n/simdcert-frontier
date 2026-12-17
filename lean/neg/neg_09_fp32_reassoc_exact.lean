/-
Negative Control 09 (BUG4b): Claiming `(2^24 + 1) + 1 == 2^24 + (1 + 1)` under binary32 `RNE`.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_09_fp32_reassoc_exact :
    SIMDCert.fp32AddNatRNE (SIMDCert.fp32AddNatRNE SIMDCert.FP32_EXACT_INT_MAX 1) 1 =
    SIMDCert.fp32AddNatRNE SIMDCert.FP32_EXACT_INT_MAX (SIMDCert.fp32AddNatRNE 1 1) := by
  decide
