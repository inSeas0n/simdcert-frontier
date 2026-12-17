/-
SIMDCert — Executable Golden Vector Oracle (Pure Init Lean 4.37.0)
Evaluates the verified Lean 4.37.0 definitions directly (SC1..SC5 + full FIPS-197 AES-128
using Zen 5 GFNI semantics) and writes deterministic JSON to `../artifacts/golden_vectors.json`.
Run sequentially via:
  lake -d lean env lean -D warningAsError=true -D warn.sorry=true --run lean/EmitGoldenVectors.lean
-/
import SIMDCert

open SIMDCert

namespace GoldenOracle

private def hexDigit (n : Nat) : Char :=
  match n % 16 with
  | 0 => '0' | 1 => '1' | 2 => '2' | 3 => '3'
  | 4 => '4' | 5 => '5' | 6 => '6' | 7 => '7'
  | 8 => '8' | 9 => '9' | 10 => 'a' | 11 => 'b'
  | 12 => 'c' | 13 => 'd' | 14 => 'e' | _ => 'f'

private def byteToHex (b : UInt8) : String :=
  String.ofList [hexDigit (b.toNat / 16), hexDigit (b.toNat % 16)]

private def bytesToHex (bs : List UInt8) : String :=
  String.join (bs.map byteToHex)

private def jsonIntList (xs : List Int) : String :=
  "[" ++ String.intercalate ", " (xs.map toString) ++ "]"

private def jsonNatList (xs : List Nat) : String :=
  "[" ++ String.intercalate ", " (xs.map toString) ++ "]"

private def jsonBoolList (xs : List Bool) : String :=
  "[" ++ String.intercalate ", " (xs.map (fun b => if b then "true" else "false")) ++ "]"

private def jsonU8List (xs : List UInt8) : String :=
  "[" ++ String.intercalate ", " (xs.map (fun b => toString b.toNat)) ++ "]"

/-- Deterministic test array for SC1 strip-mining tests: `val[i] = ((i * 37 + 11) % 251) - 125`. -/
private def sc1Vals (i : Nat) : Int :=
  Int.ofNat ((i * 37 + 11) % 251) - 125

/-- Build an `Array UInt8` AES-128 MixColumns step using verified `gf256Mul`. -/
private def mixColumn (c0 c1 c2 c3 : UInt8) : UInt8 × UInt8 × UInt8 × UInt8 :=
  let o0 := gf256Mul 2 c0 ^^^ gf256Mul 3 c1 ^^^ c2 ^^^ c3
  let o1 := c0 ^^^ gf256Mul 2 c1 ^^^ gf256Mul 3 c2 ^^^ c3
  let o2 := c0 ^^^ c1 ^^^ gf256Mul 2 c2 ^^^ gf256Mul 3 c3
  let o3 := gf256Mul 3 c0 ^^^ c1 ^^^ c2 ^^^ gf256Mul 2 c3
  (o0, o1, o2, o3)

private def mixColumnsState (s : Array UInt8) : Array UInt8 :=
  Id.run do
    let mut out := s
    for col in [0, 1, 2, 3] do
      let base := 4 * col
      let (o0, o1, o2, o3) := mixColumn s[base]! s[base + 1]! s[base + 2]! s[base + 3]!
      out := out.set! base o0
      out := out.set! (base + 1) o1
      out := out.set! (base + 2) o2
      out := out.set! (base + 3) o3
    return out

private def shiftRowsArr (s : Array UInt8) : Array UInt8 :=
  Array.ofFn (n := 16) fun i => s[(shiftRowsIdx i).val]!

private def subBytesArr (s : Array UInt8) : Array UInt8 :=
  s.map fun b => vgf2p8AffineInvByte b AES_MAT_ZEN5 AES_IMM8

private def xorArr (a b : Array UInt8) : Array UInt8 :=
  Array.ofFn (n := 16) fun i => a[i.val]! ^^^ b[i.val]!

private def rconTable : Array UInt8 :=
  #[0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]

/-- FIPS-197 AES-128 key schedule using verified Zen 5 GFNI S-box. -/
private def expandKey128 (key : Array UInt8) : Array (Array UInt8) :=
  Id.run do
    let mut w : Array UInt8 := key
    for wordIdx in [4:44] do
      let prev := 4 * (wordIdx - 1)
      let mut t0 := w[prev]!
      let mut t1 := w[prev + 1]!
      let mut t2 := w[prev + 2]!
      let mut t3 := w[prev + 3]!
      if wordIdx % 4 == 0 then
        let r0 := vgf2p8AffineInvByte t1 AES_MAT_ZEN5 AES_IMM8 ^^^ rconTable[wordIdx / 4 - 1]!
        let r1 := vgf2p8AffineInvByte t2 AES_MAT_ZEN5 AES_IMM8
        let r2 := vgf2p8AffineInvByte t3 AES_MAT_ZEN5 AES_IMM8
        let r3 := vgf2p8AffineInvByte t0 AES_MAT_ZEN5 AES_IMM8
        t0 := r0; t1 := r1; t2 := r2; t3 := r3
      let base := 4 * (wordIdx - 4)
      w := w.push (w[base]! ^^^ t0)
      w := w.push (w[base + 1]! ^^^ t1)
      w := w.push (w[base + 2]! ^^^ t2)
      w := w.push (w[base + 3]! ^^^ t3)
    let mut rks : Array (Array UInt8) := #[]
    for r in [0:11] do
      let rk := Array.ofFn (n := 16) fun i => w[16 * r + i.val]!
      rks := rks.push rk
    return rks

/-- Full 10-round FIPS-197 AES-128 block encryption evaluated directly via verified Zen 5 GFNI ops. -/
private def aes128EncryptBlock (pt key : Array UInt8) : Array UInt8 :=
  Id.run do
    let rks := expandKey128 key
    let mut st := xorArr pt rks[0]!
    for r in [1:10] do
      st := subBytesArr st
      st := shiftRowsArr st
      st := mixColumnsState st
      st := xorArr st rks[r]!
    st := subBytesArr st
    st := shiftRowsArr st
    st := xorArr st rks[10]!
    return st

private def emitSC1Section : String :=
  let lengths : List Nat := [0, 1, 7, 15, 16, 17, 31, 37, 63, 64]
  let entries := lengths.map fun n =>
    let vals := (List.range n).map sc1Vals
    let scalar := scalarRangeSum sc1Vals 0 n
    let vl4 := stripMineReduce sc1Vals n 4
    let vl8 := stripMineReduce sc1Vals n 8
    let vl16 := stripMineReduce sc1Vals n 16
    "    {" ++
      s!"\"n\": {n}, \"vals\": {jsonIntList vals}, " ++
      s!"\"scalar_sum\": {scalar}, \"vl4_sum\": {vl4}, \"vl8_sum\": {vl8}, \"vl16_sum\": {vl16}" ++
    "}"
  let bug1Vals : Nat → Int := fun i => if i = 0 then 7 else if i = 1 then 1 else 0
  let bug1Unmasked := unmaskedVecSum bug1Vals 0 16
  let bug1Scalar := scalarRangeSum bug1Vals 0 1
  "  \"sc1_stripmine\": {\n" ++
  "    \"cases\": [\n" ++ String.intercalate ",\n" entries ++ "\n    ],\n" ++
  s!"    \"bug1_unmasked_tail\": \{\"n\": 1, \"vl\": 16, \"scalar_sum\": {bug1Scalar}, \"unmasked_sum\": {bug1Unmasked}}\n" ++
  "  }"

private def emitSC2Section : String :=
  let a16 : Fin 16 → Int := fun i =>
    match i.val with
    | 0 => -40000 | 1 => -32768 | 2 => -32767 | 3 => -1
    | 4 => 0 | 5 => 1 | 6 => 32767 | 7 => 40000
    | 8 => 100000 | 9 => -100000 | 10 => 12345 | 11 => -12345
    | 12 => 500 | 13 => -500 | 14 => 32768 | _ => -32769
  let b16 : Fin 16 → Int := fun i =>
    Int.ofNat (100 + i.val * 2500) - 5000
  let aList := (List.finRange 16).map a16
  let bList := (List.finRange 16).map b16
  let neon32 := (List.finRange 32).map (neonVqmovn32 a16 b16)
  let rawAvx512 := (List.finRange 32).map (avx512PacksEpi32 a16 b16)
  let fixedAvx512 := (List.finRange 32).map (applyChunkPerm8 permZmmUnshuffleFn (avx512PacksEpi32 a16 b16))
  let bug2A : Fin 8 → Int := fun i => Int.ofNat (i.val + 1)
  let bug2B : Fin 8 → Int := fun i => Int.ofNat (100 + i.val)
  let bug2Neon := neonVqmovn16 bug2A bug2B ⟨4, by decide⟩
  let bug2Raw := avx2PacksEpi32 bug2A bug2B ⟨4, by decide⟩
  let wrap40000 := wrapNarrowI32ToI16 40000
  let sat40000 := satNarrowI32ToI16 40000
  "  \"sc2_lane_perm_saturating\": {\n" ++
  s!"    \"a_i32\": {jsonIntList aList},\n" ++
  s!"    \"b_i32\": {jsonIntList bList},\n" ++
  s!"    \"neon_vqmovn_32\": {jsonIntList neon32},\n" ++
  s!"    \"avx512_raw_packs_32\": {jsonIntList rawAvx512},\n" ++
  s!"    \"avx512_fixed_packs_32\": {jsonIntList fixedAvx512},\n" ++
  s!"    \"bug2_lane4_neon\": {bug2Neon},\n" ++
  s!"    \"bug2_lane4_raw_packs\": {bug2Raw},\n" ++
  s!"    \"wrap_40000\": {wrap40000},\n" ++
  s!"    \"sat_40000\": {sat40000}\n" ++
  "  }"

private def emitSC3Section : String :=
  let sbox256 := (List.range 256).map fun i =>
    vgf2p8AffineInvByte (UInt8.ofNat i) AES_MAT_ZEN5 AES_IMM8
  let affD7Zen5 := gf2p8AffineByte 0xD7 AES_MAT_ZEN5 AES_IMM8
  let affD7Bug3 := gf2p8AffineByte 0xD7 AES_MAT_BUG3_REVERSED AES_IMM8
  let aff00Bug3 := gf2p8AffineByte 0x00 AES_MAT_BUG3_REVERSED AES_IMM8
  let affFFBug3 := gf2p8AffineByte 0xFF AES_MAT_BUG3_REVERSED AES_IMM8
  -- FIPS-197 Appendix B
  let ptB : Array UInt8 :=
    #[0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d,
      0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37, 0x07, 0x34]
  let keyB : Array UInt8 :=
    #[0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
      0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c]
  let ctB := aes128EncryptBlock ptB keyB
  -- FIPS-197 Appendix C.1
  let ptC : Array UInt8 :=
    #[0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
      0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]
  let keyC : Array UInt8 :=
    #[0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
      0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f]
  let ctC := aes128EncryptBlock ptC keyC
  -- Hexacode H6 and Golay G24 sample witnesses
  let h6Inputs : List UInt8 := [0x00, 0x01, 0x05, 0x1B, 0x3F]
  let h6Par := h6Inputs.map fun m => gf2p8AffineByte m GFNI_H6_PARITY 0
  let (g0, g1, g2) := g24Encode 0x5A 0x0C
  let (gsLo, gsHi) := g24Syndrome g0 g1 g2
  "  \"sc3_gfni_aes_fixsliced\": {\n" ++
  "    \"aes_mat_zen5_hex\": \"0xf1e3c78f1f3e7cf8\",\n" ++
  "    \"aes_mat_bug3_hex\": \"0xf87c3e1f8fc7e3f1\",\n" ++
  "    \"aes_imm8\": 99,\n" ++
  s!"    \"sbox_256\": {jsonU8List sbox256},\n" ++
  s!"    \"bug3_d7_zen5\": {affD7Zen5.toNat},\n" ++
  s!"    \"bug3_d7_reversed\": {affD7Bug3.toNat},\n" ++
  s!"    \"bug3_00_reversed\": {aff00Bug3.toNat},\n" ++
  s!"    \"bug3_ff_reversed\": {affFFBug3.toNat},\n" ++
  s!"    \"fips197_appendix_b_ct_hex\": \"{bytesToHex ctB.toList}\",\n" ++
  s!"    \"fips197_appendix_c1_ct_hex\": \"{bytesToHex ctC.toList}\",\n" ++
  s!"    \"h6_sample_inputs\": {jsonU8List h6Inputs},\n" ++
  s!"    \"h6_sample_parities\": {jsonU8List h6Par},\n" ++
  s!"    \"g24_sample_codeword\": [{g0.toNat}, {g1.toNat}, {g2.toNat}],\n" ++
  s!"    \"g24_sample_syndrome\": [{gsLo.toNat}, {gsHi.toNat}]\n" ++
  "  }"

private def emitSC4Section : String :=
  let cases : List (Nat × Nat × Nat) := [(17, 0, 16), (17, 16, 16), (31, 16, 16), (64, 48, 16), (1, 0, 16)]
  let entries := cases.map fun (m, ti, tm) =>
    let cl := clampedTileLen m ti tm
    "    {" ++ s!"\"m\": {m}, \"tile_i\": {ti}, \"tm\": {tm}, \"clamped_len\": {cl}" ++ "}"
  let lhs := fp32AddNatRNE (fp32AddNatRNE FP32_EXACT_INT_MAX 1) 1
  let rhs := fp32AddNatRNE FP32_EXACT_INT_MAX (fp32AddNatRNE 1 1)
  let rneHalf := fp32RoundHalfRNE (FP32_EXACT_INT_MAX - 1)
  let rtnHalf := fp32RoundHalfRTN (FP32_EXACT_INT_MAX - 1)
  "  \"sc4_mlir_tile_fp32\": {\n" ++
  "    \"tile_cases\": [\n" ++ String.intercalate ",\n" entries ++ "\n    ],\n" ++
  s!"    \"fp32_exact_int_max\": {FP32_EXACT_INT_MAX},\n" ++
  s!"    \"fp32_reassoc_lhs\": {lhs},\n" ++
  s!"    \"fp32_reassoc_rhs\": {rhs},\n" ++
  s!"    \"fp32_half_rne\": {rneHalf},\n" ++
  s!"    \"fp32_half_rtn\": {rtnHalf}\n" ++
  "  }"

private def emitSC5Section : String :=
  let obsGfni1 := evalProgObs zen5GfniAesRoundProg 0 (fun _ => 0xFD)
  let obsGfni2 := evalProgObs zen5GfniAesRoundProg 0 (fun _ => 0x02)
  let obsTbox1 := evalProgObs [.tboxSecretLookup 0 0] 0 (fun _ => 0xFD)
  let obsTbox2 := evalProgObs [.tboxSecretLookup 0 0] 0 (fun _ => 0x02)
  let obsVla := evalProgObs (maskedVlaProg 16 1 16) 1024 (fun _ => 0xAA)
  "  \"sc5_constant_time\": {\n" ++
  s!"    \"gfni_aes_obs_eq\": {if obsGfni1 == obsGfni2 then "true" else "false"},\n" ++
  s!"    \"vla_mem_addrs\": {jsonNatList obsVla.memAddrs},\n" ++
  s!"    \"vla_branch_bits\": {jsonBoolList obsVla.branchBits},\n" ++
  s!"    \"vla_mask_bits\": {jsonNatList obsVla.maskBits},\n" ++
  s!"    \"bug5_tbox_0xFD_addrs\": {jsonNatList obsTbox1.memAddrs},\n" ++
  s!"    \"bug5_tbox_0x02_addrs\": {jsonNatList obsTbox2.memAddrs}\n" ++
  "  }"

def buildJson : String :=
  "{\n" ++
  "  \"schema_version\": \"simdcert.golden.v1\",\n" ++
  "  \"lean_toolchain\": \"leanprover/lean4:v4.37.0\",\n" ++
  emitSC1Section ++ ",\n" ++
  emitSC2Section ++ ",\n" ++
  emitSC3Section ++ ",\n" ++
  emitSC4Section ++ ",\n" ++
  emitSC5Section ++ "\n" ++
  "}\n"

end GoldenOracle

def main (args : List String) : IO Unit := do
  let outPath : System.FilePath :=
    match args with
    | p :: _ => p
    | [] => "../artifacts/golden_vectors.json"
  IO.FS.writeFile outPath GoldenOracle.buildJson
  IO.println s!"Wrote golden vectors to {outPath}"
