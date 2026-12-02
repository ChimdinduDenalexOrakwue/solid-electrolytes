# Solid-State Li⁺ Battery Electrolytes: Rust 3D Bond-Valence (BVSE) Engine & Physics–ML Interatomic Potential Fusion

[![Live Atlas](https://img.shields.io/badge/Live_Atlas-solid--electrolytes.pages.dev-16735B.svg)](https://solid-electrolytes.pages.dev)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733472.svg)](https://doi.org/10.5281/zenodo.24733472)
[![CI](https://github.com/ChimdinduDenalexOrakwue/solid-electrolytes/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/solid-electrolytes/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E7D32.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-B7410E.svg)](rust_bvse/)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--9851--042X-A6CE39.svg)](https://orcid.org/0009-0003-9851-042X)

## The Problem in Plain English

Every electric vehicle and smartphone battery today shuttles lithium ions (`Li⁺`) through a flammable liquid organic solvent. Replacing that liquid with a **solid ceramic crystal** promises safer, denser, faster-charging batteries — if lithium ions can still zip through the solid lattice at room temperature.

The catch is chemistry. The fastest solid lithium conductors discovered so far are mostly **sulfides**, which react with ordinary humid air to release **toxic hydrogen sulfide (`H₂S`) gas**, complicating manufacturing and crash safety. Finding *non-sulfide* crystals (halides, oxides, oxyhalides, borohydrides) that conduct lithium quickly, withstand high-voltage cathodes, and never evolve `H₂S` means searching across genuinely unfamiliar crystal structures — the exact regime where modern materials AI silently breaks down.

This repository releases a disorder-aware pure-Rust 3D periodic Bond-Valence Site Energy (**BVSE**) percolation engine, a strict unseen-structure out-of-distribution (**OOD**) benchmark on experimental OBELiX + strictly composition- and provenance-verified Laskowski activation-energy data, a **Physics-Informed Machine-Learning Interatomic Potential (`PhysMLIP`)** invariant fusion framework, and an audited catalog of **305 computationally screened non-sulfide Li⁺ conductors** (all `H₂S`-free, DFT $E_{\text{hull}} \le 0.05\text{ eV/atom}$, $E_g \ge 2.0\text{ eV}$, absent from OBELiX).

---

## Why Standard Approaches Fall Short

Most solid-electrolyte machine-learning benchmarks split crystal datasets randomly or by element combination. That hides structural leakage: **100% of crystal structural prototypes are shared between train and test** (confirmed directly in the official OBELiX split: `14/14` prototypes shared in the 599-entry set and `12/12` in the 321-structure crystallographic information file (`CIF`) set, whose public `all_randomized_cifs` release includes symmetry-preserving random coordinate perturbations and `61/321` `close match = Yes` entries). Under prototype memorization, composition fingerprints (`Magpie`), 3D graph networks (`CGCNN-3D`), and universal machine-learning interatomic potentials (`CHGNet`, `MACE-MP-0`) look impressively accurate simply by recognizing familiar crystal families.

Once we enforce **8-fold Strict Unseen Crystal Structure + Unseen Chemical System Cross-Validation** — zero shared structural prototype *and* zero shared element combination between train and test — **every mainstream ML, GNN, and MLIP baseline drops to negative $R^2$ relative to the pooled evaluation mean**: `Magpie CatBoost` ($R^2 = -0.618$), `Magpie RF` ($R^2 = -0.539$), `CGCNN-3D` ($R^2 = -0.415$, $\rho = +0.071$), `MACE-MP-0` ($R^2 = -0.150$), `Dual MLIP` ($R^2 = -0.064$), and `CHGNet` ($R^2 = -0.026$). Note that directly predicting each fold's training mean yields pooled $R^2 = -0.124$ (dashed reference line below): `CHGNet` and `Dual MLIP` exceed that fold-training-mean baseline while remaining below zero, whereas `MACE-MP-0`, `CGCNN-3D`, and `Magpie` fall below both.

<p align="center">
  <img src="docs/figures/ood_prototype_cliff.svg" alt="Strict unseen-structure generalization cliff: pure ML, GNN, and MLIP models drop to negative R2 relative to pooled mean while 3D Bond-Valence transport physics and Physics-Informed MLIP fusion remain positive" width="100%" />
</p>

---

## How It Works (The Core Idea)

### The Intuition: Mapping 3D Ion Tunnels Inside Disordered Crystals

Shrink down to the size of a lithium ion trying to travel from one side of a repeating crystal cell to the opposite side. Whether you can cross rapidly depends on two physical realities that composition fingerprints miss:

1. **Continuous 3D migration tunnels:** You need an unbroken periodic path across the unit cell with low electrostatic energy barriers ($E_{a,\text{3D}}$) and wide enough geometric bottlenecks ($r_{b,\text{3D}}$) to squeeze between framework anions.
2. **Partial occupancy ("disorder") unlocks fast conduction:** In real ceramic electrolytes, lithium ions rarely sit in neatly filled rows; **`249 / 321` (`77.6%`)** of experimental OBELiX crystals have partially occupied sites whose vacancies flatten the energy landscape. Most crystal-graph and MLIP pipelines either discard fractional occupancies or expand expensive disordered supercells.

### Technical Architecture

1. **Pure-Rust Disorder-Aware 3D Periodic Bond-Valence (BVSE) & Crystal-Lattice Percolation Engine (`rust_bvse/`):**
   - Computes Adams–Rao softBV Morse + screened-Coulomb energy grids weighted natively by exact crystallographic occupancies $w_j \in (0, 1]$ — handling all `249/321` disordered experimental CIFs directly without supercell splitting.
   - Extracts exact 1D/2D/3D periodic percolation barriers via Kruskal Union-Find tracking a 3D crystal-lattice ($\mathbb{Z}^3$) winding-vector basis (ranks 1, 2, 3), exact 1D/2D/3D hard-sphere ionic bottleneck radii, and damped-Wolf Madelung potentials.
   - Processes the entire `321`-CIF OBELiX dataset on a `0.22 Å` grid in **`19.2 s`** (`321/321` structures solved cleanly), achieving **Pearson $r = 0.9942$, Spearman $\rho = 0.9894$**, median $|\Delta E_{a,\text{3D}}| = 0.0278\text{ eV}$ against the reference Python BVSE package `BVlain` on ordered crystals while strictly preserving $0 \le E_{a,\text{1D}} \le E_{a,\text{2D}} \le E_{a,\text{3D}}$ and $r_{b,\text{3D}} \le r_{b,\text{2D}} \le r_{b,\text{1D}} \le r_{\text{cav}}$ on `321/321` CIFs.

2. **Unfitted Transport Signal & Physics-Informed MLIP Invariant Fusion (`src/solid_electrolytes/`):**
   - **Unseen crystal structures (Prototype-OOD):** Disorder-aware 3D transport physics holds positive generalization (`3D Transport Physics (Physics-Only)`: **$R^2 = +0.243$, MAE = `1.979` decades, $\rho = +0.467$, AUROC = `0.7035`**; `Physics-Informed MLIP Fusion (PhysMLIP)`: **$R^2 = +0.221$, MAE = `2.027` decades, $\rho = +0.459$, AUROC = `0.7028`**), outperforming every pure ML/GNN/MLIP baseline at conservative two-sided paired 5,000-bootstrap **$p = 0.0002$** and whole-chemical-system grouped sensitivity **$p_{\text{grp}} \le 0.0012$**. Even a single **unfitted** (training-free) analytical index combining Li-sublattice disorder with inverse 3D BVSE barrier ($\Phi_0 = (S_{\text{config}} + 0.25 f_{\text{vac}})/(0.25 + E_{a,\text{3D}}^{\text{BVSE}})$) reaches global $\rho = +0.538$ / AUROC = `0.755` on **Uncensored OBELiX (`n = 285`)**, $\rho = +0.562$ / AUROC = `0.775` on **Full OBELiX (`n = 321`)**, and $\rho = +0.579$ / AUROC = `0.809` on the official OBELiX test split.
   - **Unseen chemical systems in known crystal families (Chemical-System OOD):** Fusing compact, disorder-invariant `CHGNet` + `MACE-MP-0` site-energy statistics with 3D transport physics (`Physics-Informed MLIP Fusion`, **MAE = `1.380`**, $R^2 = +0.557$, $\rho = +0.695$) improves MAE over standalone physics (`1.415`, $R^2 = +0.532$) at sample-level two-sided **$p = 0.0304$**, attenuating to **$p_{\text{grp}} = 0.0744$** under whole-chemical-system grouped resampling (on full `n = 321`, $\Delta\text{MAE} = -0.069$, $p = 0.0024$, $p_{\text{grp}} = 0.0256$). Under chemical-system holdout, `PhysMLIP` sits narrowly below Naive 960-D Fusion ($R^2 = +0.558$) and `PhysMLIP + Magpie` ($R^2 = +0.571$) while preserving strong unseen-prototype robustness.
   - **Strictly verified experimental activation energies ($E_a$, `n = 202`):** Matching OBELiX CIFs to Laskowski et al. strictly by `Laskowski ID` + verified normalized reduced stoichiometry (resolving polymorphs solely by exact ICSD ID or exact space group + conductivity, excluding `1` conflicting multi-$E_a$ record, `0` ambiguous merges) yields `n = 202` verified crystals where **`PhysMLIP_Invariant_Fusion` leads every unseen-prototype metric** (**MAE = `0.183 eV`, $\rho = +0.647$, $R^2 = +0.265$**, two-sided $p = 0.0002$ both sample-level and whole-chemsys grouped against every pure ML/GNN/MLIP baseline).

---

## Real-World Impact & Key Verified Results

### 1. Rust 3D Periodic Bond-Valence (BVSE) Engine Parity & Throughput (`rust_bvse`)

| Benchmark Metric | Result | Reference / Verification |
|---|---|---|
| Full OBELiX throughput (`321` CIFs, `0.22 Å` grid) | **19.2 s** (`321/321` solved cleanly) | Includes all `249/321` (`77.6%`) disordered CIFs |
| Ordered-crystal parity vs. `BVlain` (`47` finite / `53` ordered CIFs ≤ 60 sites) | **Pearson $r = 0.9942$, Spearman $\rho = 0.9894$**, median $\|\Delta E_{a,\text{3D}}\| = 0.0278\text{ eV}$ | `Li4GeO4` `0.0003 eV`, `Li7P3S11` `0.0075 eV`, `LiAlCl4` `0.0110 eV`, `Li3ClO` `0.0164 eV` (`BVlain` crashed on `5` ordered CIFs and took `33.94 s` on `47` CIFs alone) |
| Exact mathematical invariants (`321/321` CIFs) | $0 \le E_{a,\text{1D}} \le E_{a,\text{2D}} \le E_{a,\text{3D}}$ and $r_{b,\text{3D}} \le r_{b,\text{2D}} \le r_{b,\text{1D}} \le r_{\text{cav}}$ | Audited deterministically in `tests/` and `verify_electrolytes.py` |

### 2. Strict Unseen-Structure & Unseen-Chemical-System Benchmarks (OBELiX $\log_{10}\sigma_{\text{RT}}$ & Verified Laskowski $E_a$)

| Model | Unseen Structures ($n = 285$) MAE [95% CI] | Unseen Structures $R^2$ | Unseen Structures $\rho$ | Unseen Structures AUROC ($\ge 10^{-4}$) | Unseen Chemical Systems ($n = 285$) MAE / $R^2$ | Exp. $E_a$ Unseen Structures ($n = 202$) MAE (eV) / $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| **3D Transport Physics (Physics-Only)** | 1.979 [1.817, 2.152] | **+0.243** | **+0.467** | 0.7035 | 1.415 / +0.532 | 0.187 / +0.236 |
| **Physics-Informed MLIP Fusion (`PhysMLIP`)** | 2.027 [1.866, 2.195] | +0.221 | +0.459 | 0.7028 | 1.380 / +0.557 | **0.183** / **+0.265** |
| **Unfitted Physics Index ($\Phi_0$, 1D OLS)** | **1.920** [1.724, 2.131] | +0.154 | +0.426 | **0.7104** | 1.818 / +0.235 | 0.206 / +0.155 |
| Physics-Informed MLIP + Magpie | 2.068 [1.905, 2.238] | +0.194 | +0.445 | 0.699 | **1.347** / **+0.571** | 0.193 / +0.205 |
| Naive 960-D Physics–MLIP Fusion | 2.229 [2.059, 2.407] | +0.076 | +0.363 | 0.660 | 1.349 / +0.558 | 0.210 / +0.128 |
| Pure CHGNet (v0.3.0) | 2.353 [2.171, 2.547] | −0.026 | +0.293 | 0.623 | 1.455 / +0.503 | 0.230 / +0.096 |
| Dual MLIP (CHGNet + MACE-MP-0) | 2.416 [2.236, 2.606] | −0.064 | +0.218 | 0.596 | 1.514 / +0.476 | 0.232 / +0.063 |
| Pure MACE-MP-0 | 2.508 [2.320, 2.706] | −0.150 | +0.155 | 0.574 | 1.597 / +0.415 | 0.240 / −0.029 |
| CGCNN-3D | 2.656 [2.428, 2.893] | −0.415 | +0.071 | 0.529 | 2.003 / −0.236 | 0.291 / −0.621 |
| Magpie RF | 3.014 [2.815, 3.220] | −0.539 | +0.073 | 0.520 | 1.513 / +0.465 | 0.290 / −0.579 |
| Magpie CatBoost | 3.001 [2.782, 3.230] | −0.618 | +0.074 | 0.529 | 1.535 / +0.466 | 0.292 / −0.590 |

*Uncensored OBELiX (`n = 285`) retains crystals with exact measured room-temperature conductivities. Out-of-fold $R^2 = 0$ uses the pooled evaluation mean; predicting each fold's training mean yields pooled $R^2 = -0.124$. On the official OBELiX test split (`n = 67`), `Physics-Informed MLIP + Magpie` achieves RMSE = `2.835` ($R^2 = +0.493$) and `Physics-Informed MLIP Fusion` achieves RMSE = `2.882` ($R^2 = +0.476$). Full CSV tables (with script model identifiers, 5,000-bootstrap CIs, exact two-sided $p$-values, and whole-chemical-system grouped sensitivity tests) live in [`results/`](results/).*

### 3. Audited Atlas of 305 Computationally Screened Non-Sulfide Li⁺ Conductors

Screening **534** real DFT-relaxed non-sulfide crystals (`502` Alexandria PBE + `32` Materials Project) with our 58-feature disorder-invariant host Physics-Informed MLIP ensemble (independently validated under Unseen Crystal Structure CV: $\log_{10}\sigma$ MAE = `2.133`, $R^2 = +0.140$, $\rho = +0.391$; repaired $E_a$ `n = 202` MAE = `0.191 eV`, $R^2 = +0.214$, $\rho = +0.617$) identifies **305 computationally screened non-sulfide candidates** (`100%` $\text{H}_2\text{S}$-free, zero OBELiX overlap, $E_{\text{hull}} \le 50\text{ meV/atom}$, electronic band gap $E_g \ge 2.0\text{ eV}$, BVSE-percolating):

<p align="center">
  <img src="docs/figures/candidate_atlas_space.svg" alt="Atlas of 305 computationally screened non-sulfide Li+ conductors across halides, oxides, oxyhalides, and borohydrides showing all 305 structures across a split barrier axis and element-calibrated stability windows" width="100%" />
</p>

- **Class breakdown:** `224` halides (`108` chlorides, `62` fluorides, `54` bromides/mixed), `50` oxides, `29` oxyhalides (`15` oxyfluorides, `14` oxychlorides), `2` borohydrides.
- **Elemental-rule moisture-handling tiers (screening estimates, not measured physical stability):** `124` estimated ambient-air (oxides, fluorides, oxyfluorides), `95` estimated dry-room (chlorides and oxychlorides), `86` estimated inert-handling (hygroscopic bromides, mixed iodides, borohydrides).
- **Thermodynamic & element-calibrated voltage window estimates:** `177` estimated cathode-compatible ($\ge 4.2\text{ V}$), `220` estimated Li-metal-compatible ($\le 0.85\text{ V}$), `130` dual-compatible estimates, `51` strictly on-hull ($E_{\text{hull}} = 0.000\text{ eV/atom}$), `137` 3D-percolating at $E_{a,\text{3D}} \le 0.5\text{ eV}$ (`39/305` anisotropic 1D-percolating structures span $1.38 < E_{a,\text{3D}} \le 4.18\text{ eV}$ while satisfying $E_{a,\text{1D}} \le 0.60\text{ eV}$).
- **Complete 305-formula catalog:** [`results/novel_nonsulfide_candidates_305.csv`](results/novel_nonsulfide_candidates_305.csv). Representative high-voltage and multi-class hits (ordered-host predictions $\pm$ 8-fold ensemble spread, repaired `n = 202` $\hat{E}_a$):

| Formula | Class | Space Group | $E_{\text{hull}}$ (eV/atom) | $E_g$ (eV) | $E_{a,\text{3D}}^{\text{BVSE}}$ (eV) | Est. Window (ECW, V vs Li/Li⁺) | Pred. $\log_{10}\sigma_{\text{ordered}}$ | Pred. $E_a$ (eV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Li2HfCl6` | Chloride | 58 ($Pnnm$) | 0.000 | 3.92 | 0.441 | 0.05 – 4.25 | −5.07 ± 0.32 | 0.56 ± 0.03 |
| `Li3ScCl6` | Chloride | 5 ($C2$) | 0.015 | 4.00 | 0.394 | 0.05 – 4.25 | −5.03 ± 0.38 | 0.59 ± 0.02 |
| `Li6MgCl8` | Chloride | 225 ($Fm\bar{3}m$) | 0.016 | 6.00 | 0.448 | 0.00 – 4.25 | −5.07 ± 0.33 | 0.55 ± 0.02 |
| `RbLiCl2` | Chloride | 122 ($I\bar{4}2d$) | 0.034 | 4.80 | 0.317 | 0.00 – 4.25 | −5.09 ± 0.23 | 0.51 ± 0.02 |
| `Li3ErBr6` | Bromide | 15 ($C2/c$) | 0.024 | 4.44 | 0.433 | 0.05 – 3.15 | −4.54 ± 0.42 | 0.51 ± 0.01 |
| `Li2ZrBr6` | Bromide | 58 ($Pnnm$) | 0.023 | 2.49 | 0.472 | 0.05 – 3.15 | −4.66 ± 0.39 | 0.49 ± 0.02 |
| `Li2Ta2(OF2)3` | Oxyfluoride | 152 ($P3_121$) | 0.000 | 3.81 | 0.312 | 0.80 – 4.25 | −6.37 ± 0.53 | 0.76 ± 0.07 |
| `Li10B14Cl2O25` | Oxychloride | 196 ($F23$) | 0.000 | 6.39 | 0.470 | 0.15 – 4.25 | −6.34 ± 0.30 | 0.82 ± 0.09 |
| `Li7Nd3Zr2O12` | Oxide (garnet) | 142 ($I4_1/acd$) | 0.014 | 4.26 | 0.477 | 0.05 – 3.70 | −6.58 ± 0.61 | 0.67 ± 0.05 |
| `KLi6TaO6` | Oxide | 166 ($R\bar{3}m$) | 0.000 | 4.39 | 0.264 | 0.80 – 3.70 | −6.97 ± 0.54 | 0.63 ± 0.04 |

---

## Limitations & Scope

1. **Static single-ion BVSE vs. collective dynamics:** BVSE assumes a rigid host framework and independent Li⁺ hops; it does not directly simulate concerted multi-ion push-pull migration (e.g., cubic LLZO, LGPS) or polyanion paddle-wheel rotation (e.g., $\text{LiBH}_4$, $\text{Li}_3\text{PS}_4$). Top hits should be promoted through ab initio / MLIP molecular dynamics (`AIMD` / `MLIP-MD`) and nudged elastic band (`NEB`) calculations prior to synthesis.
2. **Ordered DFT structures vs. disordered experimental ceramics:** Experimental OBELiX disordered ceramics conduct **3.65 orders of magnitude faster** in median than ordered entries (`-4.15` vs. `-7.80` $\log_{10}(\text{S cm}^{-1})$). Because Alexandria/MP structures are fully ordered 0 K ground states, our disorder-invariant host-framework model mitigates occupancy shift while reporting *ordered-baseline* host conductivity ($\pm$ 8-fold cross-prototype ensemble spread, not a calibrated predictive confidence interval) before aliovalent doping or mechanochemical disorder engineering.
3. **Moisture sensitivity & elemental-rule screening estimates:** Eliminating sulfur/selenium avoids toxic $\text{H}_2\text{S}$ gas evolution, but the 305-candidate catalog is *not* uniformly air-stable: elemental moisture-handling rules estimate `124` ambient-air, `95` dry-room (hygroscopic chlorides/oxychlorides), and `86` inert-handling (bromides, mixed iodides, borohydrides). Both handling tiers and electrochemical stability windows (`v_red_vs_li`, `v_ox_vs_li`) are element-calibrated thermodynamic screening approximations — not full grand-potential DFT phase diagrams or measured physical stability.
4. **Experimental dataset provenance:** Public OBELiX CIFs (`all_randomized_cifs`) incorporate symmetry-preserving coordinate perturbations and include `61/321` (`19.0%`) `close match = Yes` entries matched to related literature structures. Our strict Laskowski $E_a$ linkage retains only `202` CIFs with verified normalized reduced stoichiometry and unambiguous provenance (`1` conflicting multi-$E_a$ entry excluded, `0` ambiguous merges).

---

## Verify & Run Locally

Build and test the pure-Rust 3D periodic Bond-Valence (BVSE) engine, install Python dependencies (CPU PyTorch is sufficient), and run the full scientific test suite plus standalone independent verifier:

```bash
# Option A: Install Python library from PyPI (pure-Python physics, stability & softBV wrapper)
uv add solid-electrolytes
# or: pip install solid-electrolytes

# Option B: Clone & run full Rust 3D BVSE + reproducible verification suite
# 1. Build and test the pure-Rust 3D periodic BVSE percolation engine
cargo test --manifest-path rust_bvse/Cargo.toml
cargo build --release --manifest-path rust_bvse/Cargo.toml

# 2. Install Python package in editable mode (Python 3.10–3.13)
pip install -e ".[dev]"

# 3. Run the scientific test suite and standalone independent verifier
pytest -v tests/test_solid_electrolytes.py && python verify_electrolytes.py
```

`verify_electrolytes.py` independently audits all `321` OBELiX CIFs, `202` strictly verified Laskowski $E_a$ records (`0` ambiguous merges), strict 8-fold unseen crystal structure and chemical system splits, live re-execution of `rust_bvse` on disordered/ordered reference crystals and top novel candidates, exact metric and two-sided/grouped bootstrap recomputation from saved out-of-fold predictions, and the full 305-formula DFT-calculated non-sulfide catalog.

### Repository Map

```text
solid-electrolytes/
├── rust_bvse/                  # Pure-Rust 3D periodic BVSE, 3D lattice winding-vector percolation & Wolf Madelung crate
│   ├── Cargo.toml
│   └── src/main.rs             # Parallel Rayon engine + unit test suite
├── src/solid_electrolytes/     # Installable Python package (`import solid_electrolytes`)
│   ├── __init__.py             # Public API exports
│   ├── transport_physics.py    # Python-Rust bridge + disorder thermodynamics + anion softness descriptors
│   ├── mlip_features.py        # Collision-free ordering + CHGNet v0.3.0 / MACE-MP-0 / Magpie extractors
│   ├── cgcnn_baseline.py       # 3D periodic Crystal Graph Convolutional Neural Network baseline
│   ├── benchmark_ood.py        # Strict 8-fold unseen-structure, 5-fold unseen-chemical-system & Ea CV runner
│   ├── stability_screen.py     # H2S-free, elemental handling-tier & element-calibrated ECW auditor
│   ├── screen_candidates.py    # Disorder-invariant host ensemble screening over 534 public DFT crystals
│   ├── fetch_candidates.py     # Reproducible Alexandria PBE / Materials Project query client
│   └── data_prep.py            # OBELiX-599 / OBELiX-321 / strict Laskowski Ea harmonization & prototype audit
├── tests/
│   └── test_solid_electrolytes.py
├── results/
│   ├── novel_nonsulfide_candidates_305.csv     # Complete 305-formula audited non-sulfide catalog
│   ├── top_novel_nonsulfide_candidates.csv     # Top-25 ensemble-spread-penalized novel candidates
│   ├── top_high_voltage_cathode_candidates.csv # Top-20 est. cathode-compatible (>= 4.2 V) novel hits
│   ├── top_candidates_by_class.csv             # Balanced shortlist across halides, oxyhalides, oxides, borohydrides
│   ├── benchmark_prototype_ood_uncensored.csv  # Primary 8-fold unseen-structure + chemical-system results (n=285)
│   ├── benchmark_chemsys_ood_uncensored.csv    # 5-fold unseen-chemical-system results (n=285)
│   ├── benchmark_ea_prototype_ood.csv          # Verified experimental Ea unseen-structure results (n=202)
│   ├── paired_bootstrap_tests.csv              # Exact two-sided & whole-chemsys grouped 5,000-bootstrap tests
│   └── oof_predictions_all_regimes.csv         # Complete out-of-fold predictions for independent auditing
├── data/
│   ├── processed/              # Harmonized OBELiX-321 metadata, dataset audit, Rust physics & MLIP matrices
│   └── raw/                    # 321 OBELiX CIFs + 534 screened DFT candidate CIFs
├── docs/figures/               # Editorial SVG & PNG summary figures
└── verify_electrolytes.py      # Standalone end-to-end independent verification script
```

---

## Author, Citation & License

If you use the pure-Rust 3D periodic BVSE engine, strict unseen-prototype OOD benchmarks, or the 305-candidate non-sulfide electrolyte atlas, please cite the Zenodo preprint:

> Chimdindu Denalex Orakwue (2026). *Disorder-Aware 3D Bond-Valence Percolation and Interatomic-Potential Fusion for Solid-State Electrolyte Discovery Across Unseen Crystal Prototypes*. Zenodo. https://doi.org/10.5281/zenodo.24733472

- **Preprint (Zenodo):** [`https://doi.org/10.5281/zenodo.24733472`](https://doi.org/10.5281/zenodo.24733472) ([Zenodo Record 24733472](https://zenodo.org/records/24733472))
- **Author:** Chimdindu Denalex Orakwue — ORCID: [`0009-0003-9851-042X`](https://orcid.org/0009-0003-9851-042X)

```bibtex
@misc{orakwue_2026_24733472,
  author       = {Orakwue, Chimdindu Denalex},
  title        = {Disorder-Aware 3D Bond-Valence Percolation and
                  Interatomic-Potential Fusion for Solid-State
                  Electrolyte Discovery Across Unseen Crystal Prototypes},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24733472},
  url          = {https://doi.org/10.5281/zenodo.24733472}
}
```

Released under the [MIT License](LICENSE).
