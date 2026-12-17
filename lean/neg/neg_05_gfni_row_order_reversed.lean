/-
Negative Control 05 (BUG3): Claiming LSB-row-first `0xF87C3E1F8FC7E3F1` matches Zen 5 AES affine on `0xD7`.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_05_gfni_row_order_reversed :
    SIMDCert.gf2p8AffineByte 0xD7 SIMDCert.AES_MAT_BUG3_REVERSED SIMDCert.AES_IMM8 =
    SIMDCert.gf2p8AffineByte 0xD7 SIMDCert.AES_MAT_ZEN5 SIMDCert.AES_IMM8 := by
  decide
