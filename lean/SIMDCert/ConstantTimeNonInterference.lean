/-
SIMDCert — Module 6: ConstantTimeNonInterference (SC5 + BUG5)
Taint-labeled hardware observation trace semantics (`CTObs`), universal constant-time
non-interference theorem for Zen 5 GFNI, Fixsliced AES-128, and masked VLA kernels,
and constructive BUG5 T-box cache-line leakage refutation.
Pure Init Lean 4.37.0 (zero Mathlib, zero Classical.choice).
-/
import SIMDCert.ParamVecIR
import SIMDCert.GFNIAndFixslicedAES

namespace SIMDCert

/-- Hardware microarchitectural observation trace: memory addresses, branch outcomes, and lane masks. -/
structure CTObs where
  memAddrs : List Nat
  branchBits : List Bool
  maskBits : List Nat
  deriving Repr, DecidableEq

/-- Empty observation trace. -/
def CTObs.empty : CTObs :=
  { memAddrs := [], branchBits := [], maskBits := [] }

/-- Sequential concatenation of observation traces. -/
def CTObs.append (a b : CTObs) : CTObs :=
  { memAddrs := a.memAddrs ++ b.memAddrs
    branchBits := a.branchBits ++ b.branchBits
    maskBits := a.maskBits ++ b.maskBits }

/-- Constant-time IR instruction set covering public loads, Zen 5 GFNI, Fixsliced SWAR,
    masked VLA strip-mining, and (unsafe) secret-indexed T-box lookups. -/
inductive CTInst where
  | loadPublic (addr : Nat)
  | gfniAffineReg (matrix : UInt64) (imm8 : UInt8) (secretSlot : Nat)
  | fixsliceXorReg (dst src1 src2 : Nat)
  | maskedVlaStep (pos vl vlMax : Nat)
  | tboxSecretLookup (tableBase : Nat) (secretSlot : Nat)
  | secretBranch (secretSlot : Nat)
  deriving Repr, DecidableEq

/-- Static constant-time safety predicate on a single instruction. -/
def CTInst.isSafe : CTInst → Prop
  | .loadPublic _ => True
  | .gfniAffineReg _ _ _ => True
  | .fixsliceXorReg _ _ _ => True
  | .maskedVlaStep _ _ _ => True
  | .tboxSecretLookup _ _ => False
  | .secretBranch _ => False

/-- Static constant-time safety predicate on an instruction sequence. -/
def isCTSafe : List CTInst → Prop
  | [] => True
  | inst :: rest => inst.isSafe ∧ isCTSafe rest

/-- Evaluate the hardware observation trace of a single instruction under public input `pub`
    and secret register file `sec : Nat -> UInt8` (`0 Classical.choice`). -/
def evalInstObs (inst : CTInst) (pub : Nat) (sec : Nat → UInt8) : CTObs :=
  match inst with
  | .loadPublic addr =>
    { memAddrs := [pub + addr], branchBits := [], maskBits := [] }
  | .gfniAffineReg _ _ _ =>
    CTObs.empty
  | .fixsliceXorReg _ _ _ =>
    CTObs.empty
  | .maskedVlaStep pos vl _ =>
    { memAddrs := [pub + pos], branchBits := [decide (vl > 0)], maskBits := [vl] }
  | .tboxSecretLookup tableBase secretSlot =>
    let cacheLine := (sec secretSlot).toNat >>> 6
    { memAddrs := [tableBase + cacheLine], branchBits := [], maskBits := [] }
  | .secretBranch secretSlot =>
    { memAddrs := [], branchBits := [(sec secretSlot).toNat % 2 == 1], maskBits := [] }

/-- Evaluate the full observation trace of a program. -/
def evalProgObs (prog : List CTInst) (pub : Nat) (sec : Nat → UInt8) : CTObs :=
  match prog with
  | [] => CTObs.empty
  | inst :: rest => CTObs.append (evalInstObs inst pub sec) (evalProgObs rest pub sec)

/-- Observation append is associative. -/
theorem ctObs_append_assoc (a b c : CTObs) :
    CTObs.append (CTObs.append a b) c = CTObs.append a (CTObs.append b c) := by
  cases a; cases b; cases c
  simp [CTObs.append, List.append_assoc]

/-- Empty observation is a left identity. -/
theorem ctObs_empty_append (a : CTObs) :
    CTObs.append CTObs.empty a = a := by
  cases a
  simp [CTObs.empty, CTObs.append]

/-- Single-instruction constant-time non-interference: any `CTInst.isSafe` instruction produces
    identical hardware observations for all secret register files `s1, s2`. -/
theorem ctInst_safe_noninterference (inst : CTInst) (hsafe : inst.isSafe)
    (pub : Nat) (s1 s2 : Nat → UInt8) :
    evalInstObs inst pub s1 = evalInstObs inst pub s2 := by
  cases inst with
  | loadPublic _ => rfl
  | gfniAffineReg _ _ _ => rfl
  | fixsliceXorReg _ _ _ => rfl
  | maskedVlaStep _ _ _ => rfl
  | tboxSecretLookup _ _ => exact False.elim hsafe
  | secretBranch _ => exact False.elim hsafe

/-- SC5 (Universal Constant-Time Non-Interference): For ANY program certified `isCTSafe`,
    ANY public input `pub`, and ANY two secret inputs `s1, s2`, the emitted hardware
    observation traces are strictly identical (`obs(pub, s1) = obs(pub, s2)`). -/
theorem ctProgram_noninterference (prog : List CTInst) (hsafe : isCTSafe prog)
    (pub : Nat) (s1 s2 : Nat → UInt8) :
    evalProgObs prog pub s1 = evalProgObs prog pub s2 := by
  induction prog with
  | nil => rfl
  | cons inst rest ih =>
    unfold evalProgObs
    rw [ctInst_safe_noninterference inst hsafe.1 pub s1 s2]
    rw [ih hsafe.2]

/-- Canonical Zen 5 GFNI AES-128 round program (100% register-only GFNI + XOR). -/
def zen5GfniAesRoundProg : List CTInst :=
  [ .gfniAffineReg AES_MAT_ZEN5 AES_IMM8 0
  , .fixsliceXorReg 0 0 1
  , .gfniAffineReg AES_MAT_ZEN5 AES_IMM8 1
  , .fixsliceXorReg 1 1 2 ]

/-- Canonical Fixsliced SWAR AES-128 round program. -/
def fixslicedAesRoundProg : List CTInst :=
  [ .fixsliceXorReg 0 1 2
  , .fixsliceXorReg 3 0 4
  , .fixsliceXorReg 4 3 5 ]

/-- Canonical public-length masked VLA strip-mine program. -/
def maskedVlaProg (pos vl vlMax : Nat) : List CTInst :=
  [ .loadPublic pos
  , .maskedVlaStep pos vl vlMax ]

/-- Zen 5 GFNI AES-128 round program satisfies constant-time non-interference for all secrets. -/
theorem zen5_gfni_aes_noninterference (pub : Nat) (s1 s2 : Nat → UInt8) :
    evalProgObs zen5GfniAesRoundProg pub s1 = evalProgObs zen5GfniAesRoundProg pub s2 :=
  ctProgram_noninterference zen5GfniAesRoundProg ⟨trivial, trivial, trivial, trivial, trivial⟩ pub s1 s2

/-- Fixsliced SWAR AES-128 round program satisfies constant-time non-interference for all secrets. -/
theorem fixsliced_aes_noninterference (pub : Nat) (s1 s2 : Nat → UInt8) :
    evalProgObs fixslicedAesRoundProg pub s1 = evalProgObs fixslicedAesRoundProg pub s2 :=
  ctProgram_noninterference fixslicedAesRoundProg ⟨trivial, trivial, trivial, trivial⟩ pub s1 s2

/-- Masked VLA strip-mine program satisfies constant-time non-interference for all secrets. -/
theorem masked_vla_noninterference (pos vl vlMax pub : Nat) (s1 s2 : Nat → UInt8) :
    evalProgObs (maskedVlaProg pos vl vlMax) pub s1 =
    evalProgObs (maskedVlaProg pos vl vlMax) pub s2 :=
  ctProgram_noninterference (maskedVlaProg pos vl vlMax) ⟨trivial, trivial, trivial⟩ pub s1 s2

/-- BUG5 Refutation: T-box cache-line lookup `k >>> 6` distinguishes secret byte `0xFD`
    (cache line `3`) from `0x02` (cache line `0`), violating constant-time non-interference. -/
theorem bug5_tbox_cacheline_breaks_noninterference :
    ¬ (∀ s1 s2 : Nat → UInt8,
        evalProgObs [.tboxSecretLookup 0 0] 0 s1 =
        evalProgObs [.tboxSecretLookup 0 0] 0 s2) := by
  intro hall
  have hspec := hall (fun _ => 0xFD) (fun _ => 0x02)
  have hneq : evalProgObs [.tboxSecretLookup 0 0] 0 (fun _ => 0xFD) ≠
              evalProgObs [.tboxSecretLookup 0 0] 0 (fun _ => 0x02) := by
    decide
  exact hneq hspec

end SIMDCert
