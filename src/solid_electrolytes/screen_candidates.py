"""Screen 534 real public DFT non-sulfide crystals (Alexandria PBE + Materials Project).

Uses our flagship prototype-invariant PhysMLIP_Invariant_Fusion architecture restricted
to disorder-invariant host-framework descriptors to mitigate experimental-disordered vs.
ordered-DFT occupancy shift between 77.6%-disordered OBELiX CIFs and ordered DFT cells.

Every candidate is audited with:
  1. Rust 3D softBV / BVSE 1D/2D/3D percolation barriers & bottleneck sphere radii
  2. CHGNet v0.3.0 + MACE-MP-0 universal MLIP energies, Li site energies & heterogeneity
  3. 8-fold Prototype-OOD bagged ensemble log10(sigma_RT) +/- fold-ensemble spread
  4. 8-fold Prototype-OOD bagged ensemble activation energy Ea (eV) +/- fold-ensemble spread
  5. Thermodynamic (DFT E_hull <= 0.05 eV/atom), electronic (DFT E_g >= 2.0 eV),
     element-calibrated electrochemical window (V_red, V_ox vs Li/Li+), and H2S-free
     moisture-handling tier screening.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

try:
    from .benchmark_ood import (
        EXTENSIVE_OR_IDENTITY_COLS,
        INVARIANT_CHGNET_SCALARS,
        INVARIANT_MACE_SCALARS,
        _fit_regularized_physics_head,
        bootstrap_metrics_ci,
        get_strict_prototype_ood_splits,
        load_all_features,
    )
    from .mlip_features import extract_chgnet_features, extract_mace_features
    from .paths import resolve_cif_path, resolve_data_dir, resolve_project_root
    from .transport_physics import extract_transport_physics_for_structures
except ImportError:
    from benchmark_ood import (
        EXTENSIVE_OR_IDENTITY_COLS,
        INVARIANT_CHGNET_SCALARS,
        INVARIANT_MACE_SCALARS,
        _fit_regularized_physics_head,
        bootstrap_metrics_ci,
        get_strict_prototype_ood_splits,
        load_all_features,
    )
    from mlip_features import extract_chgnet_features, extract_mace_features
    from paths import resolve_cif_path, resolve_data_dir, resolve_project_root
    from transport_physics import extract_transport_physics_for_structures

warnings.filterwarnings("ignore")

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

BASE_DIR = resolve_project_root(Path(__file__))
DATA_DIR = resolve_data_dir(BASE_DIR)
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"

# Occupancy-only columns present in disordered experimental CIFs but identically 0/1 in ordered DFT cells
DISORDER_ONLY_COLS = {
    "li_occ_mean",
    "li_occ_min",
    "li_occ_std",
    "li_frac_partial_sites",
    "li_vacancy_frac",
    "li_config_entropy",
    "li_mixed_site_frac",
    "fw_frac_partial_sites",
    "fw_config_entropy",
    "disorder_x_inv_ea3d",
}


def extract_candidate_features() -> Dict[str, object]:
    """Run Rust 3D BVSE + CHGNet + MACE-MP-0 on all public non-sulfide candidate CIFs."""
    data_dir = resolve_data_dir(BASE_DIR)
    proc_dir = data_dir / "processed"
    cat = pd.read_csv(proc_dir / "public_candidates_catalog.csv")
    phys_path = proc_dir / "candidates_physics_features.parquet"
    chg_s_path = proc_dir / "candidates_chgnet_scalars.parquet"
    chg_e_path = proc_dir / "candidates_chgnet_embeddings.npz"
    mace_s_path = proc_dir / "candidates_mace_scalars.parquet"
    mace_e_path = proc_dir / "candidates_mace_embeddings.npz"

    items_phys = []
    items_mlip = []
    for _, r in cat.iterrows():
        s = Structure.from_file(resolve_cif_path(r["cif_rel_path"], BASE_DIR, data_dir))
        cid = str(r["id"])
        items_phys.append((cid, s, str(r["reduced_composition"]), None))
        items_mlip.append((cid, s))

    if not phys_path.exists():
        t0 = time.time()
        print(f"1/3 Running Rust 3D BVSE + transport physics on {len(items_phys)} public candidates...", flush=True)
        phys_df = extract_transport_physics_for_structures(items_phys, resolution=0.22, r_cut=8.0, max_threads=4)
        phys_df.to_parquet(phys_path, index=False)
        print(f"    Done in {time.time() - t0:.1f}s (NaNs={int(phys_df.isna().sum().sum())})", flush=True)
    else:
        phys_df = pd.read_parquet(phys_path)

    if not chg_s_path.exists():
        t0 = time.time()
        print(f"2/3 Running CHGNet v0.3.0 universal MLIP on {len(items_mlip)} candidates (MPS)...", flush=True)
        chg_df, chg_embs = extract_chgnet_features(items_mlip)
        chg_df.to_parquet(chg_s_path, index=False)
        np.savez_compressed(chg_e_path, **chg_embs)
        print(f"    Done in {time.time() - t0:.1f}s (OK={int(chg_df['chgnet_ok'].sum())}/{len(chg_df)})", flush=True)
    else:
        chg_df = pd.read_parquet(chg_s_path)
        chg_embs = dict(np.load(chg_e_path, allow_pickle=True))

    if not mace_s_path.exists():
        t0 = time.time()
        print(f"3/3 Running MACE-MP-0 universal MLIP on {len(items_mlip)} candidates (CPU<=4)...", flush=True)
        mace_df, mace_embs = extract_mace_features(items_mlip, model_size="small", device="cpu")
        mace_df.to_parquet(mace_s_path, index=False)
        np.savez_compressed(mace_e_path, **mace_embs)
        print(f"    Done in {time.time() - t0:.1f}s (OK={int(mace_df['mace_ok'].sum())}/{len(mace_df)})", flush=True)
    else:
        mace_df = pd.read_parquet(mace_s_path)
        mace_embs = dict(np.load(mace_e_path, allow_pickle=True))

    return {
        "cat": cat,
        "phys": phys_df,
        "chg_s": chg_df,
        "chg_e": chg_embs,
        "mace_s": mace_df,
        "mace_e": mace_embs,
    }


def _fit_predict_host_invariant_fusion(
    X_phys_tr: np.ndarray,
    X_mlip_tr: np.ndarray,
    E_chg_li_tr: np.ndarray,
    y_tr: np.ndarray,
    X_phys_te: np.ndarray,
    X_mlip_te: np.ndarray,
    E_chg_li_te: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Prototype-invariant & disorder-invariant PhysMLIP host-framework predictor."""
    X_tr = np.hstack([X_phys_tr, X_mlip_tr])
    X_te = np.hstack([X_phys_te, X_mlip_te])
    p_joint = _fit_regularized_physics_head(X_tr, y_tr, X_te, seed=seed)

    imp_c, scl_c = SimpleImputer(strategy="median"), StandardScaler()
    Ec_tr = scl_c.fit_transform(imp_c.fit_transform(E_chg_li_tr))
    Ec_te = scl_c.transform(imp_c.transform(E_chg_li_te))
    pca_li = PCA(n_components=4, random_state=seed)
    Zli_tr, Zli_te = pca_li.fit_transform(Ec_tr), pca_li.transform(Ec_te)

    p_joint_li = _fit_regularized_physics_head(
        np.hstack([X_tr, Zli_tr]), y_tr, np.hstack([X_te, Zli_te]), seed=seed + 13
    )
    return 0.65 * p_joint + 0.35 * p_joint_li


def screen_public_candidates() -> pd.DataFrame:
    """Validate disorder-invariant host PhysMLIP on OBELiX OOD, then screen all 534 DFT candidates."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ob = load_all_features()
    meta: pd.DataFrame = ob["meta"]

    # Intensive + disorder-invariant host-framework physics columns
    inv_phys_cols: List[str] = ob["inv_phys_cols"]
    host_idx = [i for i, c in enumerate(inv_phys_cols) if c not in DISORDER_ONLY_COLS]
    host_cols = [inv_phys_cols[i] for i in host_idx]

    X_phys_ob = ob["X_phys_inv"][:, host_idx]
    X_mlip_ob = np.hstack([ob["X_chg_s"], ob["X_mace_s"]])
    E_chg_li_ob = ob["E_chg"][:, 64:128]  # CHGNet Li-site embedding

    # 1. Validate Disorder-Invariant Host-Framework Fusion strictly on OBELiX Prototype-OOD CV
    proto_splits = get_strict_prototype_ood_splits(meta)
    mask_unc = (meta["is_censored"] == 0).values
    y_exact = meta["log10_sigma_exact"].values.astype(np.float64)
    y_ea = meta["ea_exp_ev"].values.astype(np.float64)
    mask_ea = np.isfinite(y_ea)
    sup4 = meta["is_superionic_1e4"].values.astype(int)

    oof_host_sigma = np.full(len(meta), np.nan)
    oof_host_ea = np.full(len(meta), np.nan)

    for fi, (_, tr_all, te_all) in enumerate(proto_splits):
        tr_u = np.array([i for i in tr_all if mask_unc[i]], dtype=int)
        te_u = np.array([i for i in te_all if mask_unc[i]], dtype=int)
        if len(te_u):
            oof_host_sigma[te_u] = _fit_predict_host_invariant_fusion(
                X_phys_ob[tr_u], X_mlip_ob[tr_u], E_chg_li_ob[tr_u], y_exact[tr_u],
                X_phys_ob[te_u], X_mlip_ob[te_u], E_chg_li_ob[te_u], seed=42 + fi,
            )
        tr_e = np.array([i for i in tr_all if mask_ea[i]], dtype=int)
        te_e = np.array([i for i in te_all if mask_ea[i]], dtype=int)
        if len(te_e):
            oof_host_ea[te_e] = _fit_predict_host_invariant_fusion(
                X_phys_ob[tr_e], X_mlip_ob[tr_e], E_chg_li_ob[tr_e], y_ea[tr_e],
                X_phys_ob[te_e], X_mlip_ob[te_e], E_chg_li_ob[te_e], seed=142 + fi,
            )

    val_sigma = bootstrap_metrics_ci(y_exact[mask_unc], oof_host_sigma[mask_unc], sup4[mask_unc], n_boot=5000, seed=2026)
    val_ea = bootstrap_metrics_ci(y_ea[mask_ea], oof_host_ea[mask_ea], n_boot=5000, seed=2026)
    n_ea = int(mask_ea.sum())
    print(
        f"\nDisorder-Invariant Host-Framework OOD Validation (for ordered DFT screening):\n"
        f"  log10(sigma_RT) (n=285): MAE={val_sigma['mae']:.3f} [{val_sigma['mae_ci_lo']:.3f}, {val_sigma['mae_ci_hi']:.3f}], "
        f"rho={val_sigma['spearman']:+.3f}, R2={val_sigma['r2']:+.3f}, AUROC={val_sigma['auroc_1e4']:.3f}\n"
        f"  Ea (eV)         (n={n_ea}): MAE={val_ea['mae']:.3f} [{val_ea['mae_ci_lo']:.3f}, {val_ea['mae_ci_hi']:.3f}], "
        f"rho={val_ea['spearman']:+.3f}, R2={val_ea['r2']:+.3f}",
        flush=True,
    )

    with open(RESULTS_DIR / "host_framework_ood_validation.json", "w") as f:
        json.dump(
            {
                "n_host_physics_features": len(host_cols),
                "n_sigma_eval": int(mask_unc.sum()),
                "n_ea_eval": n_ea,
                "sigma_ood_285": val_sigma,
                f"ea_ood_{n_ea}": val_ea,
            },
            f,
            indent=2,
        )

    # 2. Extract candidate features & align strictly to OBELiX feature columns
    cand_data = extract_candidate_features()
    cat: pd.DataFrame = cand_data["cat"].copy()
    c_ids = cat["id"].astype(str).tolist()

    phys_c = cand_data["phys"].set_index("id").loc[c_ids].reset_index()
    chg_s_c = cand_data["chg_s"].set_index("id").loc[c_ids].reset_index()
    mace_s_c = cand_data["mace_s"].set_index("id").loc[c_ids].reset_index()

    chg_map = {str(k): i for i, k in enumerate(cand_data["chg_e"]["ids"])}
    chg_ord = [chg_map[i] for i in c_ids]

    X_phys_c = phys_c[host_cols].values.astype(np.float64)
    X_mlip_c = np.hstack(
        [
            chg_s_c[INVARIANT_CHGNET_SCALARS].values.astype(np.float64),
            mace_s_c[INVARIANT_MACE_SCALARS].values.astype(np.float64),
        ]
    )
    E_chg_li_c = cand_data["chg_e"]["chgnet_li_fea"][chg_ord].astype(np.float64)

    # 3. 8-Fold Prototype-OOD Bagged Ensemble Inference (mean + epistemic std)
    print(f"\nScoring {len(cat)} public DFT non-sulfide candidates with 8-fold Prototype-OOD ensemble...", flush=True)
    ens_sigma = []
    ens_ea = []
    for fi, (_, tr_all, _) in enumerate(proto_splits):
        tr_u = np.array([i for i in tr_all if mask_unc[i]], dtype=int)
        ens_sigma.append(
            _fit_predict_host_invariant_fusion(
                X_phys_ob[tr_u], X_mlip_ob[tr_u], E_chg_li_ob[tr_u], y_exact[tr_u],
                X_phys_c, X_mlip_c, E_chg_li_c, seed=200 + fi,
            )
        )
        tr_e = np.array([i for i in tr_all if mask_ea[i]], dtype=int)
        ens_ea.append(
            _fit_predict_host_invariant_fusion(
                X_phys_ob[tr_e], X_mlip_ob[tr_e], E_chg_li_ob[tr_e], y_ea[tr_e],
                X_phys_c, X_mlip_c, E_chg_li_c, seed=300 + fi,
            )
        )

    ens_sigma_arr = np.vstack(ens_sigma)
    ens_ea_arr = np.vstack(ens_ea)

    out = cat.copy()
    out["pred_log10_sigma_rt"] = np.mean(ens_sigma_arr, axis=0)
    out["pred_log10_sigma_std"] = np.std(ens_sigma_arr, axis=0)
    out["pred_sigma_rt_s_cm"] = 10.0 ** out["pred_log10_sigma_rt"]
    out["pred_ea_ev"] = np.mean(ens_ea_arr, axis=0)
    out["pred_ea_std"] = np.std(ens_ea_arr, axis=0)

    for col in [
        "bvse_ea_1d_ev", "bvse_ea_2d_ev", "bvse_ea_3d_ev", "bvse_perc_dim_0p5ev",
        "bvse_acc_vol_0p5ev", "bvse_acc_vol_1p0ev",
        "bottleneck_r_1d_a", "bottleneck_r_2d_a", "bottleneck_r_3d_a", "cavity_r_max_a",
        "void_vol_frac_gt_0p5a", "madelung_li_mean", "madelung_li_std", "bvs_mismatch_abs",
        "li_li_min_dist_a", "li_li_mean_nn_a", "li_li_frac_close_2p5a",
        "li_per_vol_a3", "vol_per_atom_a3", "anion_polarizability_mean", "li_poly_distortion",
    ]:
        out[col] = phys_c[col].values

    out["chgnet_e_per_atom"] = chg_s_c["chgnet_e_per_atom"].values
    out["chgnet_li_site_e_mean"] = chg_s_c["chgnet_li_site_e_mean"].values
    out["chgnet_li_site_e_max"] = chg_s_c["chgnet_li_site_e_max"].values
    out["chgnet_li_site_e_std"] = chg_s_c["chgnet_li_site_e_std"].values
    out["mace_e_per_atom"] = mace_s_c["mace_e_per_atom"].values
    out["mace_li_desc_hetero"] = mace_s_c["mace_li_desc_hetero"].values

    # Transparent physical audit flags
    out["passes_bvse_percolation"] = (
        (out["bvse_ea_3d_ev"] <= 0.85) | (out["bvse_ea_1d_ev"] <= 0.60)
    ).astype(int)
    out["passes_dft_thermo_elec"] = (
        (out["e_hull_ev_atom"] <= 0.05)
        & ((out["band_gap_ev"] >= 2.0) | out["band_gap_ev"].isna())
        & (out["is_h2s_free"] == 1)
        & (out["is_nontoxic_earth_abundant"] == 1)
    ).astype(int)
    out["passes_high_voltage_cathode"] = (out["v_ox_vs_li"] >= 4.20).astype(int)

    # Ensemble-spread-penalized ranking score (mean - 1.0 * fold_ensemble_std)
    out["pred_log10_sigma_lcb"] = out["pred_log10_sigma_rt"] - 1.0 * out["pred_log10_sigma_std"]

    out = out.sort_values("pred_log10_sigma_lcb", ascending=False).reset_index(drop=True)
    out.to_csv(RESULTS_DIR / "screened_candidates_all_534.csv", index=False)

    # Strictly NOVEL (out-of-OBELiX), DFT-verified (E_hull <= 0.05, E_g >= 2.0), H2S-free, BVSE-percolating shortlist
    verified_pool = out[
        (out["in_obelix_train"] == 0)
        & (out["e_hull_ev_atom"] <= 0.05)
        & (out["band_gap_ev"] >= 2.0)
        & (out["is_h2s_free"] == 1)
        & (out["is_nontoxic_earth_abundant"] == 1)
        & (out["passes_bvse_percolation"] == 1)
        & (out["bottleneck_r_1d_a"] >= 0.22)
    ].copy()
    verified_unique = verified_pool.drop_duplicates(subset=["reduced_composition"]).reset_index(drop=True)
    verified_unique.to_csv(RESULTS_DIR / "novel_nonsulfide_candidates_305.csv", index=False)

    top_25 = verified_unique.head(25).copy()
    top_25.to_csv(RESULTS_DIR / "top_novel_nonsulfide_candidates.csv", index=False)

    top_hv = verified_unique[verified_unique["v_ox_vs_li"] >= 4.20].head(20).copy()
    top_hv.to_csv(RESULTS_DIR / "top_high_voltage_cathode_candidates.csv", index=False)

    # Also save stratified top-5 per non-sulfide class (halide, oxyhalide, oxide, borohydride)
    strat_parts = []
    for acls in ["halide", "oxyhalide", "oxide", "borohydride"]:
        sub = verified_unique[verified_unique["anion_class"] == acls].head(6)
        if len(sub):
            strat_parts.append(sub)
    if strat_parts:
        pd.concat(strat_parts, ignore_index=True).to_csv(
            RESULTS_DIR / "top_candidates_by_class.csv", index=False
        )

    pos_ctrl = out[out["in_obelix_train"] == 1].head(15).copy()
    pos_ctrl.to_csv(RESULTS_DIR / "screening_positive_controls.csv", index=False)

    show_cols = [
        "id", "reduced_composition", "anion_class", "space_group_num",
        "pred_log10_sigma_rt", "pred_log10_sigma_std", "pred_ea_ev",
        "bvse_ea_1d_ev", "bvse_ea_3d_ev", "bottleneck_r_3d_a",
        "e_hull_ev_atom", "band_gap_ev", "v_red_vs_li", "v_ox_vs_li",
    ]
    print(f"\nVerified novel non-sulfide pool: {len(verified_unique)} unique formulas")
    print("Class breakdown:", verified_unique["anion_class"].value_counts().to_dict())
    print("\n=== TOP 15 VERIFIED NOVEL NON-SULFIDE SOLID ELECTROLYTE CANDIDATES ===")
    print(top_25[show_cols].head(15).to_string(index=False))
    print("\n=== TOP 10 HIGH-VOLTAGE (>=4.2V CATHODE-STABLE) NOVEL CANDIDATES ===")
    print(top_hv[show_cols].head(10).to_string(index=False))
    print("\n=== POSITIVE CONTROLS (KNOWN OBELiX NON-SULFIDES) ===")
    print(pos_ctrl[show_cols].head(10).to_string(index=False))
    return out


if __name__ == "__main__":
    screen_public_candidates()
