/-
SIMDCert — Axiom Audit Script
Prints transitive axiom dependencies for all 78 theorems in the 6-module Pure-Init Lean 4.37.0 tower.
Every theorem must report ONLY constructive Init axioms (zero sorryAx, zero Classical.choice,
zero Lean.ofReduceBool, zero Lean.trustCompiler).
-/
import SIMDCert

-- Module 1: ParamVecIR (8)
#print axioms SIMDCert.secLevel_join_comm
#print axioms SIMDCert.secLevel_join_assoc
#print axioms SIMDCert.secLevel_join_idem
#print axioms SIMDCert.secLevel_join_public_left
#print axioms SIMDCert.exists_valid_stripmine
#print axioms SIMDCert.exists_valid_gfni_aes
#print axioms SIMDCert.exists_valid_tile
#print axioms SIMDCert.exists_param_kernel_witness

-- Module 2: VLAStripMineSoundness (13)
#print axioms SIMDCert.stepVl_pos
#print axioms SIMDCert.stepVl_le_rem
#print axioms SIMDCert.stepVl_le_vlMax
#print axioms SIMDCert.stripMine_terminates
#print axioms SIMDCert.stripMine_in_bounds
#print axioms SIMDCert.maskzLane_active
#print axioms SIMDCert.maskzLane_inactive
#print axioms SIMDCert.tailUndisturbed_preserves_inactive
#print axioms SIMDCert.maskzVecSum_eq_scalarRange
#print axioms SIMDCert.scalarRangeSum_split
#print axioms SIMDCert.stripMineReduceFuel_eq_scalarRange
#print axioms SIMDCert.stripMineReduce_eq_scalarSum
#print axioms SIMDCert.bug1_unmasked_tail_refutation

-- Module 3: LanePermAndSaturating (11)
#print axioms SIMDCert.perm0xD8_involution
#print axioms SIMDCert.permZmm_left_inv
#print axioms SIMDCert.permZmm_right_inv
#print axioms SIMDCert.satNarrowI32ToI16_bounds
#print axioms SIMDCert.satNarrowI32ToI16_in_range
#print axioms SIMDCert.satNarrowI32ToI16_idempotent
#print axioms SIMDCert.satNarrowI32ToI16_monotone
#print axioms SIMDCert.avx2_packs_vpermq_0xD8_eq_neon_vqmovn
#print axioms SIMDCert.avx512_packs_permutexvar_eq_neon_vqmovn
#print axioms SIMDCert.bug2_raw_packs_scrambles_lane4
#print axioms SIMDCert.bug_wrapping_narrow_ne_sat

-- Module 4: GFNIAndFixslicedAES (28)
#print axioms SIMDCert.checkTree_sound
#print axioms SIMDCert.checkAll256_of_slices
#print axioms SIMDCert.u8Bit_pack8_all
#print axioms SIMDCert.pack8_xor
#print axioms SIMDCert.bool_xor_interchange
#print axioms SIMDCert.bool_xor8_dist
#print axioms SIMDCert.u8Bit_zero
#print axioms SIMDCert.parity8_xor
#print axioms SIMDCert.u8_xor_and_distrib
#print axioms SIMDCert.pack8_u8Bit
#print axioms SIMDCert.parity8_zero
#print axioms SIMDCert.u8And_zero_left
#print axioms SIMDCert.gf2p8AffineByte_xor
#print axioms SIMDCert.gf2p8AffineByte_zero_x
#print axioms SIMDCert.gf2p8AffineByte_imm8_split
#print axioms SIMDCert.gf256Inv_zero
#print axioms SIMDCert.gf256_mul_inv_all_nonzero
#print axioms SIMDCert.zen5_gfni_affine_eq_fips197_all256
#print axioms SIMDCert.zen5_gfni_eq_fips197_all256
#print axioms SIMDCert.zen5_gfni_fips197_anchors
#print axioms SIMDCert.bug3_reversed_agrees_00_FF_corrupts_D7
#print axioms SIMDCert.fixslice_frame_idx_roundtrip
#print axioms SIMDCert.shiftRowsIdx_period4
#print axioms SIMDCert.fixslice_frame_roundtrip
#print axioms SIMDCert.fixslice_subbytes_commutes
#print axioms SIMDCert.fixslice_shiftRows_period4
#print axioms SIMDCert.hexacode_gfni_sanity_all64
#print axioms SIMDCert.golay_g24_gfni_basis_sanity

-- Module 5: MLIRTileAndFPEnvelope (10)
#print axioms SIMDCert.clampedTile_in_bounds
#print axioms SIMDCert.clampedTile_le_tm
#print axioms SIMDCert.clampedTile_interior_full
#print axioms SIMDCert.clampedTile_tail_exact
#print axioms SIMDCert.stride_offset_no_int64_overflow
#print axioms SIMDCert.bug4a_unclamped_tile_oob
#print axioms SIMDCert.fp32_exact_int_up_to_2_24
#print axioms SIMDCert.fp32_reassoc_fails_at_2_24
#print axioms SIMDCert.fp32_rne_ne_rtn_at_binade_half
#print axioms SIMDCert.redTree_order_preserving_equiv

-- Module 6: ConstantTimeNonInterference (8)
#print axioms SIMDCert.ctObs_append_assoc
#print axioms SIMDCert.ctObs_empty_append
#print axioms SIMDCert.ctInst_safe_noninterference
#print axioms SIMDCert.ctProgram_noninterference
#print axioms SIMDCert.zen5_gfni_aes_noninterference
#print axioms SIMDCert.fixsliced_aes_noninterference
#print axioms SIMDCert.masked_vla_noninterference
#print axioms SIMDCert.bug5_tbox_cacheline_breaks_noninterference
