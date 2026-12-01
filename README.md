# Solid-State Li⁺ Battery Electrolytes: Rust 3D Periodic BVSE Engine & Physics–MLIP Fusion

[![CI](https://github.com/ChimdinduDenalexOrakwue/solid-electrolytes/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/solid-electrolytes/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E7D32.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-B7410E.svg)](rust_bvse/)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--9851--042X-A6CE39.svg)](https://orcid.org/0009-0003-9851-042X)

**Every mainstream machine-learning model for solid-state lithium electrolytes—tabular descriptors, 3D crystal graph neural networks, and universal machine-learning interatomic potentials—collapses to negative $R^2$ when asked to predict ionic conductivity in an unseen crystal structure family.** This repository releases a disorder-aware pure-Rust 3D periodic Bond-Valence Site Energy (BVSE) percolation engine, a strict zero-leakage out-of-distribution (OOD) benchmark on experimental OBELiX + Laskowski data, a Physics–MLIP invariant fusion framework, and a verified catalog of **305 novel DFT-stable, H₂S-free non-sulfide Li⁺ conductors**.

<p align="center">
  <img src="docs/figures/ood_prototype_cliff.svg" alt="Strict unseen-prototype OOD cliff: pure ML/GNN/MLIP models collapse to negative R2 while 3D BVSE physics and Physics-MLIP fusion remain positive" width="100%" />
</p>

<p align="center">
  <img src="docs/figures/candidate_atlas_space.svg" alt="Atlas of 305 novel DFT-verified air-stable non-sulfide Li+ conductors across halides, oxides, oxyhalides, and borohydrides" width="100%" />
</p>

---

## Why Existing Benchmarks Mislead—and What Changes Here

Most solid-electrolyte ML benchmarks split crystals randomly or by chemical system, leaving **100% of structural prototypes shared between train and test** (confirmed directly in the official OBELiX split: 14/14 prototypes shared in the 599-entry set and 12/12 in the 321-CIF set). Under prototype memorization, composition fingerprints (`Magpie`) and pretrained potentials (`CHGNet`, `MACE-MP-0`) appear accurate. Once we enforce **8-fold Strict Prototype + Chemical-System OOD CV** (zero shared structural prototype *and* zero shared chemical system between train and test):

- **Pure ML collapses completely:** `Magpie RF` ($R^2 = -0.539$), `Magpie CatBoost` ($R^2 = -0.618$), `CGCNN-3D` ($R^2 = -0.415$, $\rho = +0.071$), `MACE-MP-0` ($R^2 = -0.150$), and `CHGNet` ($R^2 = -0.026$) all perform worse than predicting a constant mean.
- **Disorder-aware 3D transport physics holds positive generalization:** Our pure-Rust 3D periodic BVSE + $\mathbb{Z}^3$ winding-vector percolation engine (`rust_bvse`) handles all **249/321 (77.6%) partially occupied disordered experimental CIFs** natively—without splitting supercells or discarding fractional occupancies—achieving **$R^2 = +0.243$, MAE = 1.979 decades, $\rho = +0.467$** (`Ablation_Physics_Only`) and **$R^2 = +0.221$, MAE = 2.027 decades, $\rho = +0.459$** (`PhysMLIP_Invariant_Fusion`), beating every pure ML/GNN/MLIP baseline with paired 5,000-bootstrap **$p = 0.0002$**.
- **Even a zero-parameter physical composite works out-of-the-box:** A single raw descriptor combining Li-sublattice disorder with inverse 3D BVSE percolation barrier (`disorder_x_inv_ea3d`) reaches global $\rho = +0.538$ / AUROC = 0.755 (`Unc285`), $\rho = +0.562$ / AUROC = 0.775 (`Full321`), and $\rho = +0.579$ / AUROC = 0.809 on the official OBELiX test split—with zero learned weights.
- **On novel chemical systems within known structural families (Chemsys-OOD),** fusing compact, disorder-invariant CHGNet + MACE-MP-0 site-energy statistics with 3D transport physics (`PhysMLIP_Invariant_Fusion`) significantly outperforms physics alone (**MAE 1.380 vs. 1.415**, $R^2 = +0.557$, $\rho = +0.695$, paired bootstrap $p_{1\text{s}} = 0.0152$).

---

## Core Verified Results

### 1. Rust 3D Periodic BVSE Engine Parity & Throughput (`rust_bvse`)

`rust_bvse` computes Adams–Rao softBV Morse + screened-Coulomb energy grids weighted by exact crystallographic occupancies $w_j \in (0,1]$, exact 1D/2D/3D periodic percolation barriers via Kruskal Union-Find tracking a $\mathbb{Z}^3$ lattice winding-vector basis (ranks 1, 2, 3), exact 1D/2D/3D hard-sphere ionic bottleneck radii, and damped-Wolf Madelung potentials.

| Benchmark Metric | Result | Reference / Verification |
|---|---|---|
| Full OBELiX throughput (`321` CIFs, `0.22 Å` grid) | **19.2 s** (`0` crashes, `0` NaNs) | Includes all `249/321` (`77.6%`) disordered CIFs |
| Ordered-crystal parity vs. `BVlain` (`47` finite / `53` ordered CIFs ≤ 60 sites) | **Pearson $r = 0.9942$, Spearman $\rho = 0.9894$**, median $\|\Delta E_{a,\text{3D}}\| = 0.0278\text{ eV}$ | `Li4GeO4` `0.0003 eV`, `Li7P3S11` `0.0075 eV`, `LiAlCl4` `0.0110 eV`, `Li3ClO` `0.0164 eV` (`BVlain` crashed on `5` ordered CIFs and took `33.94 s` on `47` CIFs alone) |
| Exact mathematical invariants (`321/321` CIFs) | $0 \le E_{a,\text{1D}} \le E_{a,\text{2D}} \le E_{a,\text{3D}}$ and $r_{b,\text{3D}} \le r_{b,\text{2D}} \le r_{b,\text{1D}} \le r_{\text{cav}}$ | Audited deterministically in `tests/` and `verify_electrolytes.py` |

### 2. Strict Zero-Leakage OOD Benchmarks (OBELiX $\log_{10}\sigma_{\text{RT}}$ & Laskowski $E_a$)

| Model | Prototype-OOD Unc285 MAE [95% CI] | Prototype-OOD $R^2$ | Prototype-OOD $\rho$ | Prototype-OOD AUROC ($\ge 10^{-4}$) | Chemsys-OOD Unc285 MAE / $R^2$ | Exp. $E_a$ Proto-OOD ($n=236$) MAE (eV) / $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| **Ablation_Physics_Only** | **1.979** [1.817, 2.152] | **+0.243** | **+0.467** | **0.703** | 1.415 / +0.532 | **0.182** / **+0.183** |
| **PhysMLIP_Invariant_Fusion** | 2.027 [1.866, 2.195] | +0.221 | +0.459 | 0.703 | **1.380** / **+0.557** | 0.185 / +0.182 |
| **ZeroShot_Physics_Formula** (1D OLS) | 1.920 [1.724, 2.131] | +0.154 | +0.426 | 0.710 | 1.818 / +0.235 | 0.200 / +0.123 |
| PhysMLIP_Fusion_plus_Magpie | 2.068 [1.905, 2.238] | +0.194 | +0.445 | 0.699 | **1.347** / **+0.571** | 0.194 / +0.122 |
| Baseline_Pure_CHGNet | 2.353 [2.171, 2.547] | −0.026 | +0.293 | 0.623 | 1.455 / +0.503 | 0.229 / +0.039 |
| Baseline_Dual_MLIP | 2.416 [2.236, 2.606] | −0.064 | +0.218 | 0.596 | 1.514 / +0.476 | 0.232 / +0.020 |
| Baseline_Pure_MACE_MP0 | 2.508 [2.320, 2.706] | −0.150 | +0.155 | 0.574 | 1.597 / +0.415 | 0.240 / −0.055 |
| Baseline_CGCNN_3D | 2.656 [2.428, 2.893] | −0.415 | +0.071 | 0.529 | 2.003 / −0.236 | 0.257 / −0.359 |
| Baseline_Magpie_RF | 3.014 [2.815, 3.220] | −0.539 | +0.073 | 0.520 | 1.513 / +0.465 | 0.295 / −0.759 |
| Baseline_Magpie_CatBoost | 3.001 [2.782, 3.230] | −0.618 | +0.074 | 0.529 | 1.535 / +0.466 | 0.288 / −0.754 |

*On the official OBELiX test split (`n=67`), `PhysMLIP_Fusion_plus_Magpie` achieves RMSE = 2.835 ($R^2 = +0.493$) and `PhysMLIP_Invariant_Fusion` achieves RMSE = 2.882 ($R^2 = +0.476$). Full CSV tables with 5,000-bootstrap CIs and paired significance tests live in [`results/`](results/).*

### 3. Verified Catalog of 305 Novel DFT-Stable Non-Sulfide Li⁺ Conductors

Screening **534** real DFT-relaxed non-sulfide crystals (`502` Alexandria PBE + `32` Materials Project) using a 58-feature disorder-invariant host PhysMLIP ensemble (independently validated under Prototype-OOD: $\log_{10}\sigma$ MAE = 2.133, $R^2 = +0.140$, $\rho = +0.391$; $E_a$ MAE = 0.191 eV, $R^2 = +0.155$, $\rho = +0.544$) identifies **305 unique novel, H₂S-free formulas** satisfying $E_{\text{hull}} \le 50\text{ meV/atom}$, $E_g \ge 2.0\text{ eV}$, and zero OBELiX overlap:

- **Class breakdown:** `224` halides (`108` chlorides, `62` fluorides, `54` bromides/mixed), `50` oxides, `29` oxyhalides (`15` oxyfluorides, `14` oxychlorides), `2` borohydrides.
- **Electrochemical & thermodynamic filters:** `177` cathode-compatible ($\ge 4.2\text{ V}$), `220` Li-metal-compatible ($\le 0.85\text{ V}$), `130` dual-compatible, `51` strictly on-hull ($E_{\text{hull}} = 0.000\text{ eV/atom}$), `137` 3D-percolating at $E_{a,\text{3D}} \le 0.5\text{ eV}$.
- **Representative high-voltage & multi-class hits** (complete 305-formula catalog in [`results/novel_nonsulfide_candidates_305.csv`](results/novel_nonsulfide_candidates_305.csv)):

| Formula | Class | Space Group | $E_{\text{hull}}$ (eV/at) | $E_g$ (eV) | $E_{a,\text{3D}}^{\text{BVSE}}$ (eV) | Est. ECW (V vs Li/Li⁺) | Pred. $\log_{10}\sigma_{\text{ordered}}$ | Pred. $E_a$ (eV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Li2HfCl6` | Chloride | 58 ($Pnnm$) | 0.000 | 3.92 | 0.441 | 0.05 – 4.25 | −5.07 ± 0.32 | 0.53 ± 0.02 |
| `Li3ScCl6` | Chloride | 5 ($C2$) | 0.015 | 4.00 | 0.394 | 0.05 – 4.25 | −5.03 ± 0.38 | 0.56 ± 0.01 |
| `Li6MgCl8` | Chloride | 225 ($Fm\bar{3}m$) | 0.016 | 6.00 | 0.448 | 0.00 – 4.25 | −5.07 ± 0.33 | 0.52 ± 0.03 |
| `RbLiCl2` | Chloride | 122 ($I\bar{4}2d$) | 0.034 | 4.80 | 0.317 | 0.00 – 4.25 | −5.09 ± 0.23 | 0.48 ± 0.02 |
| `Li3ErBr6` | Bromide | 15 ($C2/c$) | 0.024 | 4.44 | 0.433 | 0.05 – 3.15 | −4.54 ± 0.42 | 0.49 ± 0.02 |
| `Li2ZrBr6` | Bromide | 58 ($Pnnm$) | 0.023 | 2.49 | 0.472 | 0.05 – 3.15 | −4.66 ± 0.39 | 0.46 ± 0.02 |
| `Li2Ta2(OF2)3` | Oxyfluoride | 152 ($P3_121$) | 0.000 | 3.81 | 0.312 | 0.80 – 4.25 | −6.37 ± 0.53 | 0.71 ± 0.05 |
| `Li10B14Cl2O25` | Oxychloride | 196 ($F23$) | 0.000 | 6.39 | 0.470 | 0.15 – 4.25 | −6.34 ± 0.30 | 0.83 ± 0.08 |
| `Li7Nd3Zr2O12` | Oxide (garnet) | 142 ($I4_1/acd$) | 0.014 | 4.26 | 0.477 | 0.05 – 3.70 | −6.58 ± 0.61 | 0.66 ± 0.04 |
| `KLi6TaO6` | Oxide | 166 ($R\bar{3}m$) | 0.000 | 4.39 | 0.264 | 0.80 – 3.70 | −6.97 ± 0.54 | 0.62 ± 0.03 |

---

## Quick Start

```bash
# 1. Build and test the pure-Rust 3D periodic BVSE percolation engine
cargo test --manifest-path rust_bvse/Cargo.toml
cargo build --release --manifest-path rust_bvse/Cargo.toml

# 2. Install Python dependencies (Python 3.10–3.12; CPU PyTorch is sufficient)
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt

# 3. Run the scientific test suite and standalone zero-trust verifier
pytest -v tests/test_solid_electrolytes.py
python verify_electrolytes.py
```

`verify_electrolytes.py` independently audits all 321 OBELiX CIFs, zero-leakage 8-fold Prototype+Chemsys OOD splits, live re-execution of `rust_bvse` on disordered/ordered reference crystals and top novel candidates, exact metric recomputation from saved OOF predictions, and the full 305-formula DFT-verified non-sulfide catalog.

---

## Repository Layout

```text
.
├── rust_bvse/                  # Pure-Rust 3D periodic BVSE, Z^3 winding-vector percolation & Wolf Madelung crate
│   ├── Cargo.toml
│   └── src/main.rs             # Parallel Rayon engine + unit test suite
├── src/
│   ├── transport_physics.py    # Python-Rust bridge + disorder thermodynamics + anion softness descriptors
│   ├── mlip_features.py        # Collision-free ordering + CHGNet v0.3.0 / MACE-MP-0 / Magpie extractors
│   ├── cgcnn_baseline.py       # 3D periodic Crystal Graph Convolutional Neural Network baseline
│   ├── benchmark_ood.py        # Strict 8-fold Prototype+Chemsys OOD, 5-fold Chemsys-OOD & Ea CV runner
│   ├── stability_screen.py     # H2S-free, air-stability tier & element-calibrated ECW electrochemical auditor
│   ├── screen_candidates.py    # Disorder-invariant host ensemble screening over 534 public DFT crystals
│   ├── fetch_candidates.py     # Reproducible Alexandria PBE / Materials Project query client
│   └── data_prep.py            # OBELiX-599 / OBELiX-321 / Laskowski Ea harmonization & prototype audit
├── tests/
│   └── test_solid_electrolytes.py
├── results/
│   ├── novel_nonsulfide_candidates_305.csv     # Complete 305-formula verified non-sulfide catalog
│   ├── top_novel_nonsulfide_candidates.csv     # Top-25 LCB-ranked novel candidates
│   ├── top_high_voltage_cathode_candidates.csv # Top-20 cathode-compatible (>= 4.2 V) novel hits
│   ├── top_candidates_by_class.csv             # Balanced shortlist across halides, oxyhalides, oxides, borohydrides
│   ├── benchmark_prototype_ood_uncensored.csv  # Primary 8-fold Prototype+Chemsys OOD results (Unc285)
│   ├── benchmark_chemsys_ood_uncensored.csv    # 5-fold Chemsys-OOD results (Unc285)
│   ├── benchmark_ea_prototype_ood.csv          # Experimental Ea Prototype-OOD results (n=236)
│   ├── paired_bootstrap_tests.csv              # Exact 5,000-bootstrap paired significance tests
│   └── oof_predictions_all_regimes.csv         # Complete out-of-fold predictions for independent auditing
├── data/
│   ├── processed/              # Harmonized OBELiX-321 metadata, Rust physics table & MLIP feature matrices
│   └── raw/                    # 321 OBELiX CIFs + 534 screened DFT candidate CIFs
├── docs/figures/               # Editorial SVG & PNG summary figures
└── verify_electrolytes.py      # Standalone end-to-end zero-trust verification script
```

---

## Honest Physical & Chemical Limitations

1. **Static single-ion BVSE vs. collective dynamics:** BVSE assumes a rigid host framework and independent Li⁺ hops; it does not directly simulate concerted multi-ion push-pull migration (e.g., cubic LLZO, LGPS) or polyanion paddle-wheel rotation (e.g., $\text{LiBH}_4$, $\text{Li}_3\text{PS}_4$). Candidates should be promoted through AIMD / MLIP-MD and NEB calculations prior to synthesis.
2. **Ordered DFT structures understate disordered experimental conductivity:** Experimental OBELiX disordered ceramics conduct **3.65 orders of magnitude faster** in median than ordered entries (`-4.15` vs. `-7.80` $\log_{10}(\text{S cm}^{-1})$). Because Alexandria/MP structures are fully ordered 0 K ground states, our host-framework predictions conservatively report the *ordered-baseline* conductivity (often $10^{-6}$ to $10^{-4}\text{ S cm}^{-1}$ before aliovalent doping or mechanochemical disorder engineering, as observed in ball-milled $\text{Li}_3\text{YCl}_6$ and $\text{Li}_2\text{ZrCl}_6$).
3. **Moisture sensitivity of halides:** Classifying halides as **H₂S-free** avoids toxic hydrogen sulfide evolution, but chlorides and bromides remain **hygroscopic** and still require dry-room processing rather than ambient humid-air handling.
4. **Element-calibrated electrochemical windows:** The reported reduction/oxidation potentials (`v_red_vs_li`, `v_ox_vs_li`) are rapid element-calibrated screening bounds calibrated to grand-potential phase diagrams, not full convex-hull grand-potential decomposition calculations; top hits should undergo full DFT grand-potential and interfacial reactivity checks against Li metal and layered oxide cathodes.

---

## Author & Citation

**Author:** Chimdindu Denalex Orakwue — ORCID: [`0009-0003-9851-042X`](https://orcid.org/0009-0003-9851-042X)

```bibtex
@misc{Orakwue2026SolidElectrolytes,
  author       = {Orakwue, Chimdindu Denalex},
  title        = {Disorder-Aware 3D Periodic Bond-Valence Percolation and Physics--MLIP Fusion for Unseen-Prototype Solid-State Li+ Electrolytes},
  year         = {2026},
  howpublished = {GitHub repository and Zenodo preprint},
  url          = {https://github.com/ChimdinduDenalexOrakwue/solid-electrolytes}
}
```
