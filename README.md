# Solid-State Battery Electrolytes: 3D Lithium-Path Physics

[![Live Atlas](https://img.shields.io/badge/Live_Atlas-solid--electrolytes.pages.dev-16735B.svg)](https://solid-electrolytes.pages.dev)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733471.svg)](https://doi.org/10.5281/zenodo.24733471)
[![CI](https://github.com/ChimdinduDenalexOrakwue/solid-electrolytes/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/solid-electrolytes/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E7D32.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-B7410E.svg)](rust_bvse/)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--9851--042X-A6CE39.svg)](https://orcid.org/0009-0003-9851-042X)

## Why Solid-State Batteries Matter

Today's phone and electric car batteries move lithium ions (`Li⁺`) through a flammable liquid. Swapping that liquid for a solid crystal can make batteries safer, denser, and faster to charge. The catch is simple: lithium ions still need to move fast through a solid rock at room temperature.

So far, the fastest solid lithium conductors mostly contain sulfur. When sulfur crystals touch humid air, they react to form toxic hydrogen sulfide (`H₂S`) gas. That makes factory handling hard and raises crash-safety risks.

To avoid `H₂S` gas, battery makers want non-sulfide crystals like oxides, halides, oxyhalides, and borohydrides. Finding new ones means testing unfamiliar crystal shapes. That is where standard battery AI breaks down.

---

## Why Standard AI Fails on Unfamiliar Crystal Shapes

Most battery AI tests split crystal data at random or by chemical formula. That hides a big leak. In the official OBELiX benchmark, **100% of test crystal shapes also appear in the training set** (`14/14` crystal families in the 599-entry table, and `12/12` in the 321-crystal structure set).

Because train and test share the same crystal shapes, standard AI models look strong by memorizing known families. They do not learn how lithium actually moves.

We fixed this test with an 8-fold holdout across 18 heuristic crystal families (with zero shared element mixes across folds). Under this test, **every pure AI model drops below zero $R^2$** (worse than guessing the average):

- Composition models (`Magpie RF` / `CatBoost`): $R^2 = -0.539$ to $-0.618$
- 3D crystal graph network (`CGCNN-3D`): $R^2 = -0.415$, rank match $\rho = +0.071$
- Pretrained atomic-force models (`MACE-MP-0`, `Dual MLIP`, `CHGNet`): $R^2 = -0.150$ to $-0.026$

By contrast, 3D lithium-path physics stays clearly positive (**$R^2 = +0.243$**, `MAE = 1.979`, $\rho = +0.467$, `AUROC = 0.7035`). `PhysMLIP` stays positive too (**$R^2 = +0.221$**, `MAE = 2.027`, $\rho = +0.459$, `AUROC = 0.7028`, $p = 0.0002$ vs. every pure AI model). Heuristic crystal-family folds still leave some cross-fold structural analogues. So we also run a stricter `StructureMatcher` holdout that merges all analogues into 14 groups. On that stricter test, 3D physics reaches **$R^2 = +0.203$** and `PhysMLIP` reaches **$R^2 = +0.195$**. Every pure AI baseline stays negative ($-0.084$ to $-0.643$).

<p align="center">
  <img src="docs/figures/ood_prototype_cliff.svg" alt="Held-out crystal family generalization cliff (8-fold heuristic OOD; StructureMatcher holdout +0.203 / +0.195): pure ML, GNN, and MLIP models drop to negative R2 while 3D Bond-Valence transport physics and PhysMLIP remain positive" width="100%" />
</p>

---

## How 3D Lithium-Path Physics Fixes It

Picture shrinking down to the size of a single lithium ion inside a solid crystal. To cross the battery quickly, you need two things that formula-only AI cannot see:

1. **Open 3D tunnels with low energy hills.** You need a path that connects across all three sides of the crystal. Low energy hills ($E_{a,\text{3D}}$) and wide pinch points ($r_{b,\text{3D}}$) let lithium ions hop fast.
2. **Space to hop ("site disorder").** Real ceramic electrolytes rarely have neatly packed lithium rows. In OBELiX, **`249 / 321` (`77.6%`)** of real lab crystals have partly filled lithium sites. Those empty spots make hopping much easier, yet standard ordered tools crash on them.

Our pure-Rust engine (`rust_bvse/`) maps 3D Bond-Valence Site Energy (BVSE) tunnels while handling partly filled sites directly. It solves all `321 / 321` OBELiX crystals in `19.2 s` with zero errors (`r = 0.9942`, $\rho = 0.9894$ against `BVlain` on ordered crystals).

Even a single **unfitted physics score** ($\Phi_0$, using zero training labels) ranks real crystals well across all `285` uncensored OBELiX crystals ($\rho = +0.538$, `AUROC = 0.755`). After simple 1D scaling, it reaches `MAE = 1.920` and $R^2 = +0.154$ on held-out crystal families, beating every pure AI baseline.

---

## Key Verified Benchmarks

### 1. Held-Out Crystal Families & Chemical Systems (`OBELiX` & Conflict-Free `Laskowski` $E_a$)

| Model | Held-Out Families (`n=285`) MAE `[95% CI]` | Held-Out Families $R^2$ / $\rho$ | StructureMatcher (`n=285`) MAE / $R^2$ | Unseen Mixes (`n=285`) MAE / $R^2$ | Lab Barrier $E_a$ (`n=167`) MAE (eV) / $R^2$ |
|---|---:|---:|---:|---:|---:|
| **3D Transport Physics (Physics-Only)** | 1.979 `[1.817, 2.152]` | **+0.243 / +0.467** | 2.048 / **+0.203** | 1.415 / +0.532 | 0.184 / +0.292 |
| **Physics + ML Forces (`PhysMLIP`)** | 2.027 `[1.866, 2.195]` | +0.221 / +0.459 | 2.065 / +0.195 | 1.380 / +0.557 | **0.179 / +0.328** |
| **Unfitted Physics ($\Phi_0$, 1D)** | **1.920** `[1.724, 2.131]` | +0.154 / +0.426 | **1.935** / +0.149 | 1.818 / +0.235 | 0.208 / +0.200 |
| `PhysMLIP` + Magpie | 2.068 `[1.905, 2.238]` | +0.194 / +0.445 | 2.105 / +0.170 | **1.347 / +0.571** | 0.188 / +0.275 |
| Naive 960-D Physics–ML Fusion | 2.229 `[2.059, 2.407]` | +0.076 / +0.363 | 2.319 / +0.015 | 1.349 / +0.558 | 0.194 / +0.258 |
| Pure CHGNet (v0.3.0) | 2.353 `[2.171, 2.547]` | −0.026 / +0.293 | 2.426 / −0.084 | 1.455 / +0.503 | 0.210 / +0.272 |
| Dual MLIP (CHGNet + MACE-MP-0) | 2.416 `[2.236, 2.606]` | −0.064 / +0.218 | 2.503 / −0.130 | 1.514 / +0.476 | 0.216 / +0.198 |
| Pure MACE-MP-0 | 2.508 `[2.320, 2.706]` | −0.150 / +0.155 | 2.603 / −0.226 | 1.597 / +0.415 | 0.231 / +0.079 |
| CGCNN-3D | 2.656 `[2.428, 2.893]` | −0.415 / +0.071 | 2.567 / −0.289 | 2.003 / −0.236 | 0.219 / +0.159 |
| Magpie RF | 3.014 `[2.815, 3.220]` | −0.539 / +0.073 | 3.029 / −0.536 | 1.513 / +0.465 | 0.284 / −0.360 |
| Magpie CatBoost | 3.001 `[2.782, 3.230]` | −0.618 / +0.074 | 3.036 / −0.643 | 1.535 / +0.466 | 0.292 / −0.468 |

- **Lab activation energy ($E_a$, `n = 167` conflict-free crystals):** On held-out crystal families, `PhysMLIP` leads every metric (**`MAE = 0.179 eV`**, `RMSE = 0.271 eV`, $\rho = +0.728$, $R^2 = +0.328$). It beats every pure AI baseline ($p \le 0.0016$, grouped $p_{\text{grp}} \le 0.0100$). Standalone `Physics-Only` is right behind (`0.184 eV`, $\rho = +0.700$, $R^2 = +0.292$, $p \le 0.0084$, $p_{\text{grp}} \le 0.0272$).
- **Sulfur-free held-out families (`n = 191`):** Pure `CHGNet` ($\rho = +0.060$), `CGCNN` ($\rho = +0.005$), and `Magpie` ($\rho = -0.238$) stall. `Physics-Only` (`MAE = 2.089`, $\rho = +0.418$) and `PhysMLIP` (`MAE = 2.179`, $\rho = +0.386$) still rank crystals cleanly.
- **Unseen element mixes in known shapes (`n = 285`, `135` groups):** Pairing 3D physics with invariant MLIP features (`PhysMLIP`) cuts MAE from `1.415` (physics alone) to `1.380` ($R^2 = +0.557$; $p = 0.0304$, grouped $p_{\text{grp}} = 0.0744$). On full `n = 321`, $p = 0.0024$ and $p_{\text{grp}} = 0.0256$. `PhysMLIP` also beats standalone `CHGNet` (`1.455`). Two composition-heavy models reach lower MAE here (`PhysMLIP + Magpie` `1.347`, `Naive 960-D` `1.349`), though both score lower $R^2$ on held-out crystal families.

<details>
<summary><strong>Technical details: Rust BVSE parity, OBELiX audit, StructureMatcher &amp; exact bootstrap p-values</strong></summary>

- **Rust 3D BVSE Engine (`rust_bvse`):** Uses Adams–Rao softBV potentials weighted by exact partial site occupancies $w_j \in (0, 1]$, Kruskal Union-Find over $\mathbb{Z}^3$ periodic winding vectors (ranks 1, 2, 3), hard-sphere bottleneck radii, and damped-Wolf Madelung sums. Solves `321/321` OBELiX CIFs (`0.22 Å` grid) in `19.2 s` and `534/534` DFT crystals in `9.5 s` (`0` NaNs, threads capped `<= 4`). Parity vs. `BVlain` on `47` finite ordered CIFs: Pearson `r = 0.9942`, Spearman `ρ = 0.9894`, median `|ΔE_a,3D| = 0.0278 eV` (`Li4GeO4` `0.0003 eV`, `Li7P3S11` `0.0075 eV`, `LiAlCl4` `0.0110 eV`, `Li4P2O7` `0.0124 eV`). Preserves $0 \le E_{a,1D} \le E_{a,2D} \le E_{a,3D}$ and $r_{b,3D} \le r_{b,2D} \le r_{b,1D} \le r_{\text{cav}}$ on `321/321` CIFs.
- **OBELiX Dataset & Split Audit:** Public `all_randomized_cifs` apply symmetry-preserving coordinate perturbations and contain `61/321` (`19.0%`) `close match = Yes` entries plus `249/321` (`77.6%`) disordered CIFs. Out-of-fold $R^2 = 0$ uses the pooled test mean; predicting each fold's training mean gives $R^2 = -0.124$ (`-0.135` on StructureMatcher folds). On the official OBELiX test split (`n = 67`), `PhysMLIP + Magpie` gets `RMSE = 2.835` ($R^2 = +0.493$) and `PhysMLIP` gets `RMSE = 2.882` ($R^2 = +0.476$). Full `n = 321` Prototype-OOD: `ZeroShot Φ₀` `MAE 2.819`, `AUROC 0.733`; `Physics-Only` `MAE 2.907`, `R² +0.201`, `ρ +0.502`, `AUROC 0.712`; `PhysMLIP` `MAE 2.930`, `R² +0.187`, `ρ +0.498`, `AUROC 0.710`.
- **StructureMatcher Structural-Analogue Holdout:** Primary splits use `18` heuristic crystal families. Checking cross-fold pairs with `pymatgen` `StructureMatcher(ltol=0.15, stol=0.20, angle_tol=4).fit_anonymous` finds `1` raw pair (`Li3N` `fft` ↔ `Li3P` `11b`, `RMS = 0.0100`) and `21` ordered pairs. Merging all analogues yields `14` groups across `8` folds (`0` raw & `0` ordered cross-fold pairs). `Physics-Only` (`R² = +0.203`, `MAE = 2.048`) and `PhysMLIP` (`R² = +0.195`, `MAE = 2.065`, `ρ = +0.431`) stay positive while all pure AI models drop (`CHGNet -0.084`, `Dual MLIP -0.130`, `MACE-MP-0 -0.226`, `CGCNN-3D -0.289`, `Magpie -0.536 to -0.643`; all `p = 0.0002`, `p_grp <= 0.0020`). On conflict-free $E_a$ (`n = 167`), `PhysMLIP` holds `MAE = 0.179 eV`, `ρ = +0.711`, `R² = +0.318`.
- **Two-Sided 5,000-Bootstrap & Grouped Tests (Seed 2026):** Prototype-OOD (`n = 285`, `135` chemsys groups): `PhysMLIP` vs. `Magpie RF` (`ΔMAE = -0.987`, `p = 0.0002`, `p_grp = 0.0002`), `Magpie CatBoost` (`-0.974`, `p = 0.0002`, `p_grp = 0.0002`), `CGCNN-3D` (`-0.629`, `p = 0.0002`, `p_grp = 0.0012`), `Pure CHGNet` (`-0.326`, `p = 0.0002`, `p_grp = 0.0004`), `Pure MACE-MP-0` (`-0.481`, `p = 0.0002`, `p_grp = 0.0002`), `Naive 960-D` (`-0.202`, `p = 0.0002`, `p_grp = 0.0068`), `Physics-Only` (`+0.048`, `p = 0.0172`, `p_grp = 0.0732`).
- **Conflict-Free Experimental $E_a$ Provenance (`n = 167`):** Matches OBELiX CIFs to Laskowski et al. (2023) strictly by ID, reduced formula, space group, ICSD ID, and conductivity (`0.05` dex tolerance). Drops `36` conflicting entries (`0` conflicts, `0` ambiguous merges across `101` chemical systems). Full CSV tables live in [`results/`](results/).

</details>

---

## 305 Computationally Screened Non-Sulfide Candidates

We screened `534` public DFT crystals (`502` from Alexandria PBE and `32` from Materials Project) with an 8-fold `PhysMLIP` ensemble. That produced **305 non-sulfide candidates with low-barrier 3D or 1D lithium paths**. All 305 retained candidates come from Alexandria PBE. Of those 305, `231` are 3D-connected and `74` qualify via 1D channels.

<p align="center">
  <img src="docs/figures/candidate_atlas_space.svg" alt="Atlas of 305 computationally screened non-sulfide Li+ conductors across halides, oxides, oxyhalides, and borohydrides showing all 305 structures across a split barrier axis and element-calibrated stability windows" width="100%" />
</p>

Every candidate in the catalog meets five strict rules:
- **New to the benchmark:** Absent from OBELiX (`in_obelix_train = 0`).
- **No toxic `H₂S` risk:** Contains zero sulfur, selenium, or tellurium.
- **Low DFT hull-energy cutoff:** Calculated DFT energy above hull $E_{\text{hull}} \le 0.05\text{ eV/atom}$ (`51` on the hull, `254` metastable; computational screen, not lab stability proof).
- **Wide DFT band-gap cutoff:** Calculated DFT band gap $E_g \ge 2.0\text{ eV}$ (computational screen, not measured electron blocking).
- **Low-barrier 3D or 1D lithium paths:** Passes the BVSE path screen ($E_{a,\text{3D}} \le 0.85\text{ eV}$ or $E_{a,\text{1D}} \le 0.60\text{ eV}$, with bottleneck $r_{b,\text{1D}} \ge 0.22\text{ Å}$).

**Breakdown across the 305 candidates:**
- **By lithium path route:** `231` 3D-connected candidates ($E_{a,\text{3D}} \le 0.85\text{ eV}$) and `74` 1D-channel candidates ($E_{a,\text{1D}} \le 0.60\text{ eV}$ with $E_{a,\text{3D}} > 0.85\text{ eV}$).
- **By chemistry:** `224` halides (`108` chlorides, `62` fluorides, `54` bromides/mixed), `50` oxides, `29` oxyhalides (`15` oxyfluorides, `14` oxychlorides), and `2` borohydrides.
- **By estimated handling tier (elemental rules, not lab tests):** `124` est. ambient-air (oxides, fluorides, oxyfluorides). `95` est. dry-room (chlorides and oxychlorides). `86` est. inert (bromides, mixed iodides, and borohydrides).

Our blind screen surfaced known non-sulfide conductors (`Li3ScCl6`, `Li2HfCl6`, `Li3ErBr6`, `Li2ZrBr6`, `Li6MgCl8`, `Li2(OH)Cl`). It also found strong new hits like `Li2Ta2O3F6` ($E_{\text{hull}} = 0.000$, $E_{a,\text{3D}} = 0.312\text{ eV}$) and `KLi6TaO6` ($E_{\text{hull}} = 0.000$, $E_{a,\text{3D}} = 0.264\text{ eV}$).

### Representative Candidates

| Formula | Class | Space Group | $E_{\text{hull}}$ (eV/atom) | $E_g$ (eV) | $E_{a,\text{3D}}^{\text{BVSE}}$ (eV) | Est. Window (V vs Li/Li⁺) | Pred. $\log_{10}\sigma_{\text{ordered}}$ | Pred. $E_a$ (eV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Li2HfCl6` | Chloride | 58 ($Pnnm$) | 0.000 | 3.92 | 0.441 | 0.05 – 4.25 | −5.07 ± 0.32 | 0.55 ± 0.03 |
| `Li3ScCl6` | Chloride | 5 ($C2$) | 0.015 | 4.00 | 0.394 | 0.05 – 4.25 | −5.03 ± 0.38 | 0.58 ± 0.02 |
| `Li6MgCl8` | Chloride | 225 ($Fm\bar{3}m$) | 0.016 | 6.00 | 0.448 | 0.00 – 4.25 | −5.07 ± 0.33 | 0.53 ± 0.03 |
| `RbLiCl2` | Chloride | 122 ($I\bar{4}2d$) | 0.034 | 4.80 | 0.317 | 0.00 – 4.25 | −5.09 ± 0.23 | 0.51 ± 0.03 |
| `Li3ErBr6` | Bromide | 15 ($C2/c$) | 0.024 | 4.44 | 0.433 | 0.05 – 3.15 | −4.54 ± 0.42 | 0.51 ± 0.02 |
| `Li2ZrBr6` | Bromide | 58 ($Pnnm$) | 0.023 | 2.49 | 0.472 | 0.05 – 3.15 | −4.66 ± 0.39 | 0.48 ± 0.02 |
| `Li2Ta2(OF2)3` | Oxyfluoride | 152 ($P3_121$) | 0.000 | 3.81 | 0.312 | 0.80 – 4.25 | −6.37 ± 0.53 | 0.81 ± 0.06 |
| `Li10B14Cl2O25` | Oxychloride | 196 ($F23$) | 0.000 | 6.39 | 0.470 | 0.15 – 4.25 | −6.34 ± 0.30 | 0.88 ± 0.08 |
| `Li7Nd3Zr2O12` | Oxide (garnet) | 142 ($I4_1/acd$) | 0.014 | 4.26 | 0.477 | 0.05 – 3.70 | −6.58 ± 0.61 | 0.69 ± 0.04 |
| `KLi6TaO6` | Oxide | 166 ($R\bar{3}m$) | 0.000 | 4.39 | 0.264 | 0.80 – 3.70 | −6.97 ± 0.54 | 0.59 ± 0.04 |

Explore all 305 candidates in the live web atlas at **[solid-electrolytes.pages.dev](https://solid-electrolytes.pages.dev)** or in [`results/novel_nonsulfide_candidates_305.csv`](results/novel_nonsulfide_candidates_305.csv).

<details>
<summary><strong>Important limits &amp; physical calibration notes</strong></summary>

- **Ordered DFT cells vs. real lab ceramics:** Public DFT crystals are fully ordered at 0 K. Real lab ceramics with lithium-site disorder conduct `3.65` orders of magnitude faster in median (`-4.15` vs. `-7.80`). Adding vacancies via ball milling or doping often boosts conductivity by `+1.5` to `+2.5` orders of magnitude. Ensemble spreads (`±`) reflect variation across the 8 folds, not formal confidence intervals.
- **Single-ion hops vs. group motion:** BVSE tracks one moving lithium ion inside a fixed host crystal. It does not simulate multi-ion push-pull motion or rotating polyanions. Top hits should be checked with molecular dynamics (`AIMD` or `MLIP-MD`) and `NEB` before lab synthesis.
- **Rule-based estimates:** Avoiding sulfur removes toxic `H₂S` gas risk, but these 305 crystals are not all safe in humid room air. Handling tiers (`124` est. ambient-air, `95` est. dry-room, `86` est. inert) and voltage windows (`v_red_vs_li`, `v_ox_vs_li`) are fast elemental rules, not measured lab stability or full DFT phase diagrams.

</details>

---

## Verify & Run Locally

All five raw OBELiX and Laskowski CSV files (`354 KB` total) are pinned in `data/raw/obelix/` with `PROVENANCE.md` and `SHA256SUMS.txt` (override via `SOLID_ELECTROLYTES_DATA_DIR` if moving `data/`).

```bash
# Option A: Install the Python package from PyPI
uv add solid-electrolytes
# or: pip install solid-electrolytes

# Option B: Clone and run the full Rust 3D BVSE + reproducible test suite
# 1. Build and test the pure-Rust 3D BVSE engine
cargo test --manifest-path rust_bvse/Cargo.toml
cargo build --release --manifest-path rust_bvse/Cargo.toml

# 2. Install the Python package in editable mode (Python 3.10–3.13; add `ml` to retrain GNN/CatBoost)
pip install -e ".[dev]"

# 3. Run the test suite and standalone verifier
pytest -v tests/test_solid_electrolytes.py && python verify_electrolytes.py

# 4. Optional: Rebuild datasets and rerun conflict-free Ea & bootstrap checks (requires `.[ml]`)
PYTHONPATH="$PWD/src" python -m solid_electrolytes.data_prep
PYTHONPATH="$PWD/src" python -m solid_electrolytes.benchmark_ood --ea-and-bootstrap-only
```

<details>
<summary><strong>Repository map &amp; retraining note</strong></summary>

```text
solid-electrolytes/
├── rust_bvse/                  # Pure-Rust 3D periodic BVSE, Z^3 winding-vector percolation & Wolf Madelung crate
│   ├── Cargo.toml
│   └── src/main.rs             # Parallel Rayon engine + unit test suite
├── src/solid_electrolytes/     # Installable Python package (`import solid_electrolytes`)
│   ├── __init__.py             # Public API exports
│   ├── paths.py                # Repo root & SOLID_ELECTROLYTES_DATA_DIR path resolver
│   ├── transport_physics.py    # Python-Rust bridge + disorder thermodynamics + anion softness descriptors
│   ├── mlip_features.py        # Collision-free ordering + CHGNet v0.3.0 / MACE-MP-0 / Magpie extractors
│   ├── cgcnn_baseline.py       # 3D periodic Crystal Graph Convolutional Neural Network baseline
│   ├── benchmark_ood.py        # Strict 8-fold heuristic, StructureMatcher, 5-fold chemsys & conflict-free Ea CV runner
│   ├── stability_screen.py     # H2S-free, elemental handling-tier & element-calibrated ECW auditor
│   ├── screen_candidates.py    # Disorder-invariant host ensemble screening over 534 public DFT crystals
│   ├── fetch_candidates.py     # Reproducible Alexandria PBE / Materials Project query client
│   └── data_prep.py            # OBELiX-599 / OBELiX-321 / conflict-free Laskowski Ea & StructureMatcher audit
├── tests/
│   └── test_solid_electrolytes.py
├── results/                    # Verified benchmark tables, OOF predictions, bootstrap p-values & 305-candidate CSVs
├── data/                       # Pinned OBELiX/Laskowski raw CSVs (SHA256SUMS.txt) + 321 OBELiX & 534 candidate CIFs
├── docs/figures/               # Editorial SVG & PNG summary figures
├── web/                        # Interactive 305-candidate web atlas (solid-electrolytes.pages.dev)
└── verify_electrolytes.py      # Standalone end-to-end independent verification script
```

`verify_electrolytes.py` checks raw input `SHA256SUMS.txt`, all `321` OBELiX CIFs, `167` conflict-free Laskowski $E_a$ records, live `rust_bvse` outputs (`< 1e-6 eV`), exact metric and bootstrap parity (`<= 1e-6`), and the full 305-candidate catalog. Full PyTorch `CGCNN-3D` retraining shows minor seed/thread variation (`0.219–0.236 eV` MAE on conflict-free `n = 167`) without changing any conclusion.

</details>

---

## Author, Citation & License

If you use the Rust 3D BVSE engine, the unseen-shape benchmarks, or the 305-candidate atlas, please cite the Zenodo preprint:

> Chimdindu Denalex Orakwue (2026). *Disorder-Aware 3D Bond-Valence Percolation and Interatomic-Potential Fusion for Solid-State Electrolyte Discovery Across Unseen Crystal Prototypes*. Zenodo. https://doi.org/10.5281/zenodo.24733471

- **Preprint (Zenodo Concept DOI — always resolves to latest version):** [`https://doi.org/10.5281/zenodo.24733471`](https://doi.org/10.5281/zenodo.24733471)
- **Author:** Chimdindu Denalex Orakwue — ORCID: [`0009-0003-9851-042X`](https://orcid.org/0009-0003-9851-042X)

```bibtex
@misc{orakwue_2026_24733471,
  author       = {Orakwue, Chimdindu Denalex},
  title        = {Disorder-Aware 3D Bond-Valence Percolation and
                  Interatomic-Potential Fusion for Solid-State
                  Electrolyte Discovery Across Unseen Crystal Prototypes},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24733471},
  url          = {https://doi.org/10.5281/zenodo.24733471}
}
```

Released under the [MIT License](LICENSE).
