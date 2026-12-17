<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="simdcert-frontier — Verified Results Overview" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · `SIMD, CUDA & Search` · Related: [`lattice-simd`](https://github.com/inSeas0n/lattice-simd) · [`kernelguard-frontier`](https://github.com/inSeas0n/kernelguard-frontier) · [`codeccert-frontier`](https://github.com/inSeas0n/codeccert-frontier) · [Agent Index](llms.txt) · [Full Catalog](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

> **Preprint (7 pp, CC-BY-4.0):** [Monograph & BibTeX](https://jordanendres.com/papers/simdcert-frontier) · [Preprint PDF](https://jordanendres.com/papers/simdcert-frontier.pdf) · TeX in [`paper/`](paper/main.tex)

# SIMDCert (`v1.0.0`)

**Proof-Carrying Cross-ISA SIMD Translation, Zen 5 GFNI / Fixsliced Crypto MIR & MLIR CPU Nano-Kernel Certifier**

[![CI](https://github.com/inSeas0n/simdcert-frontier/actions/workflows/ci.yml/badge.svg)](https://github.com/inSeas0n/simdcert-frontier/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25315668.svg)](https://doi.org/10.5281/zenodo.25315668)
[![Lean 4.37.0](https://img.shields.io/badge/Lean-4.37.0_Pure--Init-blue)](lean/lean-toolchain)
[![Z3](https://img.shields.io/badge/Z3-23%2F23_Verified-brightgreen)](proofs/symbolic/verify_simdcert_z3.py)
[![License](https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-lightgrey)](LICENSE)

SIMDCert is a zero-GPU, proof-carrying verification and synthesis stack for SIMD kernels across **RISC-V RVV / Arm SVE / Arm Neon**, **x86-64 AVX2 & AVX-512F + GFNI + VBMI**, **constant-time Fixsliced AES-128 MIR**, **MLIR CPU register-tiled nano-kernels**, and **WebAssembly SIMD128**.

Every core theorem is machine-checked in a **Pure-`Init` Lean `4.37.0`** tower (`0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `Lean.ofReduceBool`, `0` `bv_decide`, `0` `grind`, **`0 / 78` `Classical.choice`**), cross-verified symbolically in **Z3 `5.5.0`** (`QF_LIA`, `QF_BV`, and real IEEE-754 `z3.FPSort(8, 24)` `QF_FP`), and validated bit-for-bit against a **zero-dependency C++20 / AVX-512F + GFNI native DLL** (`KERNEL32.dll` only) and an executable **constant-time 32-bit Fixsliced AES-128** & `ParamVecIR` reference interpreter.

---

## Key Verified Results (`artifacts/phase1_report.json`)

| Verification Axis | Verified Metric | Evidence |
| :--- | :--- | :--- |
| **Pure-`Init` Lean `4.37.0` Proof Tower** | **78 / 78 theorems** (`0` `Classical.choice`, `0` `sorryAx`, `0` `native_decide`) | [`lean/VerifyAxioms.lean`](lean/VerifyAxioms.lean) |
| **Negative Kernel Controls** | **10 / 10 rejected** (`rc = 1` on Lean kernel elaboration) | [`lean/neg/`](lean/neg/) |
| **Z3 Symbolic Suite (`QF_LIA` / `QF_BV` / `QF_FP`)** | **23 / 23 passed** (`SAT` anti-vacuity + `UNSAT` theorems + `BUG1`–`BUG5` witnesses) | [`proofs/symbolic/verify_simdcert_z3.py`](proofs/symbolic/verify_simdcert_z3.py) |
| **4-Way Semantic-Fidelity Parity** | **26 / 26 bit-exact** (Lean `4.37.0` $\leftrightarrow$ Zen 5 DLL $\leftrightarrow$ Z3 $\leftrightarrow$ MIR/Fixsliced) | [`artifacts/golden_vectors.json`](artifacts/golden_vectors.json) |
| **Cohort A — Cross-ISA & MLIR Nano-Kernels** | **24 / 24 certified & bit-exact** (12 XNNPack/SALTyRN + 12 MLIR FP32 tiles) | [`artifacts/phase1_report.json`](artifacts/phase1_report.json) |
| **Cohort B — Read-Only `lattice-simd` Audit** | **2,613 intrinsics** (11 files, `0` writes), `H6 [6,3,4]` (`64/64`) + `G24 [24,12,8]` (`4,096/4,096`, `P·Pᵀ = I`) | [`src/simdcert/auditor.py`](src/simdcert/auditor.py) |
| **Cohort B — Read-Only `hippo_premise_simd.wasm`** | **872 B, 4 fn exports, 20 SIMD128 ops** (`0` writes verified) | [`src/simdcert/auditor.py`](src/simdcert/auditor.py) |
| **Cohort C — FIPS-197 AES-128 & Red-Team** | **2 / 2 FIPS-197 KATs** (App. B & C.1) + **12 / 12 attacks blocked fail-closed** (`ATK-01`–`ATK-12`) | [`bench/run_all_cohorts.py`](bench/run_all_cohorts.py) |

### Quiescent Ryzen 7 9800X3D (Zen 5 AVX-512F + GFNI + VBMI, 0 B GPU)

Measured single-threaded on AMD Ryzen 7 9800X3D (`AVX512F`, `AVX512BW`, `AVX512VL`, `AVX512VBMI`, `GFNI`, `VAES` confirmed via CPUID + `_xgetbv(0)`, `CUDA_VISIBLE_DEVICES=-1`):

| Kernel (`simdcert_avx512.dll`) | Native Median (IQR) | Native Throughput | Speedup vs Pure-Python | Bit-Exact Parity |
| :--- | :---: | :---: | :---: | :---: |
| `_mm512_gf2p8affine_epi64_epi8` (1 MiB GF(2) affine) | `0.0259 ms` (`0.0023 ms`) | **38,610.04 MiB/s** | **54,453.9×** | `true` (`0` mismatches) |
| Constant-time ZMM GFNI AES-128 ECB (256 KiB, 0 LUTs) | `0.0908 ms` (`0.0009 ms`) | **2,753.30 MiB/s** | **127,044.2×** | `true` (`0` mismatches) |
| `_mm512_maskz_loadu_epi32` VLA reduce (`65,537` elems) | `0.0053 ms` (`0.0002 ms`) | **~46.1 GiB/s** | **527.9×** | `true` (`0` mismatches) |
| Clamped MLIR FP32 GEMM (`64×64×64`, zero-FMA exact) | `0.0157 ms` (`0.0004 ms`) | **33.394 GFLOPS** | **7,927.6×** | `true` (`0 ULP`) |

---

## Architecture & Five Soundness Claims (`SC1`–`SC5`)

1. **`SC1` — Parametric VLA Strip-Mining & Tail-Zeroing (`VLAStripMineSoundness.lean`)**: Proves universal termination, strict in-bounds coverage, and exact scalar reduction equivalence for arbitrary vector length `VL ≥ 1` under `maskz` / `tail_undisturbed`, refuting unmasked tail leaks (`BUG1`).
2. **`SC2` — Saturating Narrow & Cross-Lane Fixup (`LanePermAndSaturating.lean`)**: Proves signed `Int32 → Int16` clamping invariants and exact bit-for-bit equivalence of AVX2 `_mm256_packs_epi32 + vpermq 0xD8` (`[0,2,1,3]`) and AVX-512 `_mm512_packs_epi32 + permutexvar_epi64` (`[0,2,4,6,1,3,5,7]`) to Arm Neon `vqmovn_s32`, paired with a Z3 CEGIS synthesizer (`synthesize_lane_fixup`) and `BUG2` / wrapping-narrow refutations.
3. **`SC3` — Zen 5 GFNI Byte Algebra & Fixsliced AES-128 (`GFNIAndFixslicedAES.lean`)**: Models hardware `vgf2p8affineqb` MSB-row-first packing (`out[7 - r] = parity8(x & row[r]) ^ imm8[7 - r]`), proves universal $\mathbb{F}_2$-linearity over all $2^{64}$ matrices, machine-checks all 255 nonzero `GF(2^8) / 0x11B` inverses and all 256 FIPS-197 AES S-box bytes for `0xF1E3C78F1F3E7CF8` / `imm8 = 0x63`, proves Fixsliced period-4 frame round-trips (`arXiv:2612.05755`), verifies Hexacode `H6` and Curtis MOG Golay `G24` GFNI matrices, and refutes the silent `0x00`/`0xFF`-passing reversed matrix `0xF87C3E1F8FC7E3F1` at `0xD7` (`0x44 ≠ 0x87`, `BUG3`).
4. **`SC4` — MLIR Clamped Register Tiles & IEEE-754 `FP32` Envelope (`MLIRTileAndFPEnvelope.lean`)**: Proves clamped tile safety and overflow-free `int64` strides (`BUG4a`), and separates exact integer preservation up to $\pm 2^{24}$ from IEEE-754 `FP32` reassociation failure `((2^24 + 1) + 1) ≠ (2^24 + (1 + 1))` and `RNE ≠ RTN` rounding divergence (`BUG4b`) in both Lean and Z3 `z3.FPSort(8, 24)`.
5. **`SC5` — Constant-Time Non-Interference (`ConstantTimeNonInterference.lean`)**: Proves microarchitectural observation traces (`CTObs`) of Zen 5 GFNI AES-128, Fixsliced SWAR AES-128, and masked VLA strip-mining are invariant across arbitrary secrets (`s1, s2`), refuting secret-indexed T-box cache-line leaks (`BUG5`).

---

## Quickstart & Reproducibility

```powershell
# 1. Build Pure-Init Lean 4.37.0 tower, audit axioms & emit golden vectors (sequential)
Push-Location lean
lake build
lake env lean -D warningAsError=true -D warn.sorry=true VerifyAxioms.lean
lake env lean -D warningAsError=true -D warn.sorry=true --run EmitGoldenVectors.lean
Pop-Location

# 2. Compile zero-dependency C++20 / AVX-512F+GFNI DLL (VS 2022 BuildTools)
pwsh -NoLogo -NoProfile -NonInteractive -File csrc\build_msvc.ps1

# 3. Install Python package & run Z3 suite, 4-way verification, Cohorts A/B/C, and pytest
uv sync --python 3.15
uv run --no-sync python proofs/symbolic/verify_simdcert_z3.py
uv run --no-sync simdcert verify-golden
uv run --no-sync python bench/run_all_cohorts.py
uv run --no-sync python -m pytest -v
```

### CLI & Python Shim

```powershell
uv run --no-sync simdcert compile-gfni
uv run --no-sync simdcert synth-fixup --lanes 16
uv run --no-sync simdcert synth-fixup --lanes 32
uv run --no-sync simdcert audit path/to/kernel.cpp
uv run --no-sync simdcert audit path/to/module.wasm
```

---

## License & Attribution

- **Author:** Jordan D. Endres — Independent Researcher (`jdendres93@gmail.com`, ORCID [`0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X), [`jordanendres.com`](https://jordanendres.com))
- **Code License:** [MIT License](LICENSE) (`src/`, `csrc/`, `bench/`, `tests/`, `proofs/symbolic/`)
- **Proofs, Golden Vectors & Verification Data License:** [CC0 1.0 Universal](LICENSE-DATA-CC0) (`lean/`, `artifacts/golden_vectors.json`, `artifacts/phase1_report.json`)
- **AI Assistance Disclosure:** Developed with AI assistance from **Gemini 4 Neon xHigh**; every theorem, SMT query, native kernel, and benchmark claim is independently machine-checked by the Lean `4.37.0` kernel, Z3 `5.5.0`, MSVC `/W3 /WX`, and deterministic hardware parity tests.

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, Alphabet Inc., or Springer Nature / Nature Portfolio. Preprints are self-published independent technical reports; any references to Gemini or Google products denote third-party tools used or evaluated, and all trademarks belong to their respective owners.
