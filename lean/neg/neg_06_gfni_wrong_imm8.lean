/-
Negative Control 06: Claiming `imm8 = 0x00` matches FIPS-197 S-box (`imm8 = 0x63`) on `0x00`.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_06_gfni_wrong_imm8 :
    SIMDCert.vgf2p8AffineInvByte 0x00 SIMDCert.AES_MAT_ZEN5 0x00 =
    SIMDCert.fips197SboxSpec 0x00 := by
  decide
