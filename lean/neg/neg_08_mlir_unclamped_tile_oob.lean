/-
Negative Control 08 (BUG4a): Claiming unclamped register tile `tile_i = 16, r = 1` satisfies `< M` for `M = 17`.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_08_mlir_unclamped_tile_oob :
    SIMDCert.tileAccessValid 17 16 1 := by
  unfold SIMDCert.tileAccessValid
  decide
