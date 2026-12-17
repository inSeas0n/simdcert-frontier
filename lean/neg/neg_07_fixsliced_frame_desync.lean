/-
Negative Control 07: Claiming mismatched odd/even Fixsliced frame (`frame 1` unfixed by `frame 2`) preserves state.
MUST fail genuine Lean kernel elaboration (rc = 1).
-/
import SIMDCert

theorem neg_07_fixsliced_frame_desync :
    SIMDCert.permState (SIMDCert.unfixsliceFrameIdx ⟨2, by decide⟩)
      (SIMDCert.permState (SIMDCert.fixsliceFrameIdx ⟨1, by decide⟩)
        (fun i => UInt8.ofNat i.val)) ⟨1, by decide⟩ = 1 := by
  decide
