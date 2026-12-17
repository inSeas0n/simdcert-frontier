/-
Negative Control 03 (BUG2): Claiming raw `avx2PacksEpi32` without `vpermq 0xD8` equals Neon `vqmovn`.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_03_packs_without_vpermq :
    SIMDCert.avx2PacksEpi32 (fun i => Int.ofNat (i.val + 1)) (fun i => Int.ofNat (100 + i.val)) ⟨4, by decide⟩ =
    SIMDCert.neonVqmovn16 (fun i => Int.ofNat (i.val + 1)) (fun i => Int.ofNat (100 + i.val)) ⟨4, by decide⟩ := by
  decide
