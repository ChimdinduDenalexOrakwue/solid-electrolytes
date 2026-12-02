"""Strict Zero-Leakage OOD Benchmark Suite for Solid-State Li+ Electrolytes.

Evaluates an 11-model scientific ladder of baselines, ablations, and Physics + Universal MLIP
fusion models across FOUR real experimental benchmarks:
  1. 8-Fold Strict Structural-Prototype + Chemsys Held-Out CV (Prototype-OOD CV)
     - Zero prototype overlap AND zero chemical-system overlap between train and test!
     - Evaluated on BOTH uncensored measured log10(sigma_RT) (n=285) AND full OBELiX
       n=321 (including threshold-free Superionic AUROC/AUPRC at >=1e-4 & >=1e-3 S/cm).
  2. 5-Fold Chemical-System Grouped CV (Chemsys-OOD CV, 161 unique chemical systems).
  3. Official OBELiX Literature Split (train.csv -> test.csv, 254 train / 67 test CIFs).
  4. Experimental Activation Energy Ea (eV) OOD CV (strictly composition+provenance
     conflict-free OBELiX-Laskowski matched CIFs, n=167; zero SG/ICSD/sigma conflicts
     and zero ambiguous multi-Ea merges).
  5. StructureMatcher-Grouped Prototype+Chemsys OOD Sensitivity (pymatgen
     StructureMatcher(ltol=0.15, stol=0.20, angle_tol=4).fit_anonymous over all 321 CIFs
     and ordered realizations; zero heuristic prototype, chemsys, or structural-analogue overlap).

Every imputer, scaler, embedding projection, and model parameter is fitted STRICTLY inside
each outer training fold (zero transductive leakage). All metrics include exact 5,000-bootstrap
95% CIs and paired bootstrap significance tests.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

try:
    from .mlip_features import make_collision_free_ordered_structure
    from .paths import resolve_cif_path, resolve_data_dir, resolve_project_root
except ImportError:
    from mlip_features import make_collision_free_ordered_structure
    from paths import resolve_cif_path, resolve_data_dir, resolve_project_root

if TYPE_CHECKING:
    from .cgcnn_baseline import CrystalGraph

warnings.filterwarnings("ignore")

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

BASE_DIR = resolve_project_root(Path(__file__))
DATA_DIR = resolve_data_dir(BASE_DIR)
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"

# Composition-identity / extensive cell-size features excluded from prototype-invariant physics
EXTENSIVE_OR_IDENTITY_COLS = {
    "cif_volume_a3",
    "density_g_cm3",
    "frac_chalcogen",
    "frac_halogen",
    "frac_cl_br_i",
    "frac_f",
    "frac_o",
    "frac_n",
    "frac_h",
    "is_mixed_anion",
    "has_cif_li",
}

# Physically invariant universal MLIP energy & Li-site-frustration observables (no magnetic/stress noise)
INVARIANT_CHGNET_SCALARS = [
    "chgnet_e_per_atom",
    "chgnet_li_site_e_mean",
    "chgnet_li_site_e_std",
    "chgnet_li_site_e_range",
    "chgnet_li_site_e_min",
    "chgnet_li_site_e_max",
    "chgnet_li_vs_crys_e_diff",
    "chgnet_anion_site_e_mean",
    "chgnet_anion_site_e_std",
    "chgnet_li_fea_hetero",
]

INVARIANT_MACE_SCALARS = [
    "mace_e_per_atom",
    "mace_li_desc_hetero",
    "mace_li_desc_norm",
]


# ---------------------------------------------------------------------------
# Fast Exact Vectorized Bootstrap Statistics (5,000 replicates)
# ---------------------------------------------------------------------------

def _batch_spearman(yt_mat: np.ndarray, yp_mat: np.ndarray) -> np.ndarray:
    """Exact tie-aware vectorized Spearman correlation across rows (batch, n)."""
    rt = rankdata(yt_mat, axis=1)
    rp = rankdata(yp_mat, axis=1)
    rt -= rt.mean(axis=1, keepdims=True)
    rp -= rp.mean(axis=1, keepdims=True)
    num = np.sum(rt * rp, axis=1)
    den = np.sqrt(np.sum(rt * rt, axis=1) * np.sum(rp * rp, axis=1))
    return np.where(den > 1e-12, num / den, 0.0)


def _batch_auroc(ys_mat: np.ndarray, yp_mat: np.ndarray) -> np.ndarray:
    """Exact tie-aware vectorized Mann-Whitney AUROC across rows (batch, n)."""
    rp = rankdata(yp_mat, axis=1)
    n1 = ys_mat.sum(axis=1)
    n0 = ys_mat.shape[1] - n1
    valid = (n1 > 0) & (n0 > 0)
    rank_sum = np.sum(rp * ys_mat, axis=1)
    auc = np.full(ys_mat.shape[0], np.nan)
    auc[valid] = (rank_sum[valid] - n1[valid] * (n1[valid] + 1.0) / 2.0) / (n1[valid] * n0[valid])
    return auc


def _batch_auprc(ys_mat: np.ndarray, yp_mat: np.ndarray) -> np.ndarray:
    """Exact vectorized Average Precision (matches sklearn for continuous scores)."""
    order = np.argsort(-yp_mat, axis=1, kind="mergesort")
    ys_sorted = np.take_along_axis(ys_mat, order, axis=1)
    n1 = ys_sorted.sum(axis=1)
    tp_cum = np.cumsum(ys_sorted, axis=1)
    ranks = np.arange(1, ys_mat.shape[1] + 1, dtype=np.float64)[None, :]
    prec = tp_cum / ranks
    ap = np.full(ys_mat.shape[0], np.nan)
    valid = n1 > 0
    ap[valid] = np.sum(prec[valid] * ys_sorted[valid], axis=1) / n1[valid]
    return ap


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_super_1e4: Optional[np.ndarray] = None,
    is_super_1e3: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    sp = float(spearmanr(y_true, y_pred).statistic) if np.std(y_pred) > 1e-12 else 0.0
    pr = float(pearsonr(y_true, y_pred).statistic) if np.std(y_pred) > 1e-12 else 0.0
    out = {"mae": mae, "rmse": rmse, "r2": r2, "spearman": sp, "pearson": pr}
    if is_super_1e4 is not None and len(np.unique(is_super_1e4)) == 2:
        out["auroc_1e4"] = float(roc_auc_score(is_super_1e4, y_pred))
        out["auprc_1e4"] = float(average_precision_score(is_super_1e4, y_pred))
    if is_super_1e3 is not None and len(np.unique(is_super_1e3)) == 2:
        out["auroc_1e3"] = float(roc_auc_score(is_super_1e3, y_pred))
    return out


def bootstrap_metrics_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_super_1e4: Optional[np.ndarray] = None,
    is_super_1e3: Optional[np.ndarray] = None,
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Point estimates and exact 5,000-replicate percentile 95% CIs."""
    base = compute_metrics(y_true, y_pred, is_super_1e4, is_super_1e3)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx_mat = rng.integers(0, n, size=(n_boot, n))

    abs_err = np.abs(y_true - y_pred)
    sq_err = (y_true - y_pred) ** 2

    maes = abs_err[idx_mat].mean(axis=1)
    rmses = np.sqrt(sq_err[idx_mat].mean(axis=1))
    yt_b = y_true[idx_mat]
    yp_b = y_pred[idx_mat]
    ss_res = sq_err[idx_mat].sum(axis=1)
    ss_tot = np.sum((yt_b - yt_b.mean(axis=1, keepdims=True)) ** 2, axis=1)
    r2s = np.where(ss_tot > 1e-12, 1.0 - ss_res / ss_tot, np.nan)

    sps = _batch_spearman(yt_b, yp_b)

    out = dict(base)
    for name, arr in [("mae", maes), ("rmse", rmses), ("r2", r2s), ("spearman", sps)]:
        valid = arr[np.isfinite(arr)]
        out[f"{name}_ci_lo"] = float(np.percentile(valid, 2.5))
        out[f"{name}_ci_hi"] = float(np.percentile(valid, 97.5))

    if is_super_1e4 is not None and len(np.unique(is_super_1e4)) == 2:
        ys_b = is_super_1e4[idx_mat]
        aurocs = _batch_auroc(ys_b, yp_b)
        auprcs = _batch_auprc(ys_b, yp_b)
        va = aurocs[np.isfinite(aurocs)]
        vp = auprcs[np.isfinite(auprcs)]
        out["auroc_1e4_ci_lo"] = float(np.percentile(va, 2.5))
        out["auroc_1e4_ci_hi"] = float(np.percentile(va, 97.5))
        out["auprc_1e4_ci_lo"] = float(np.percentile(vp, 2.5))
        out["auprc_1e4_ci_hi"] = float(np.percentile(vp, 97.5))
    return out


def paired_bootstrap_test(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_baseline: np.ndarray,
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired 5,000-bootstrap significance test: delta = model - baseline."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx_mat = rng.integers(0, n, size=(n_boot, n))

    ae_m = np.abs(y_true - pred_model)
    ae_b = np.abs(y_true - pred_baseline)
    se_m = (y_true - pred_model) ** 2
    se_b = (y_true - pred_baseline) ** 2

    d_mae = (ae_m[idx_mat] - ae_b[idx_mat]).mean(axis=1)
    d_rmse = np.sqrt(se_m[idx_mat].mean(axis=1)) - np.sqrt(se_b[idx_mat].mean(axis=1))
    yt_b = y_true[idx_mat]
    d_sp = _batch_spearman(yt_b, pred_model[idx_mat]) - _batch_spearman(yt_b, pred_baseline[idx_mat])

    obs_d_mae = float(ae_m.mean() - ae_b.mean())
    obs_d_rmse = float(np.sqrt(se_m.mean()) - np.sqrt(se_b.mean()))
    obs_d_sp = float(spearmanr(y_true, pred_model).statistic - spearmanr(y_true, pred_baseline).statistic)

    p_mae_better = float(np.mean(d_mae >= 0.0))
    p_mae_two_sided = float(2.0 * min(np.mean(d_mae >= 0.0), np.mean(d_mae <= 0.0)))
    p_sp_better = float(np.mean(d_sp <= 0.0))
    p_sp_two_sided = float(2.0 * min(np.mean(d_sp <= 0.0), np.mean(d_sp >= 0.0)))

    return {
        "delta_mae": obs_d_mae,
        "delta_mae_ci_lo": float(np.percentile(d_mae, 2.5)),
        "delta_mae_ci_hi": float(np.percentile(d_mae, 97.5)),
        "p_mae_one_sided": max(p_mae_better, 1.0 / n_boot),
        "p_mae_two_sided": max(p_mae_two_sided, 1.0 / n_boot),
        "delta_rmse": obs_d_rmse,
        "delta_rmse_ci_lo": float(np.percentile(d_rmse, 2.5)),
        "delta_rmse_ci_hi": float(np.percentile(d_rmse, 97.5)),
        "delta_spearman": obs_d_sp,
        "delta_spearman_ci_lo": float(np.percentile(d_sp, 2.5)),
        "delta_spearman_ci_hi": float(np.percentile(d_sp, 97.5)),
        "p_spearman_one_sided": max(p_sp_better, 1.0 / n_boot),
        "p_spearman_two_sided": max(p_sp_two_sided, 1.0 / n_boot),
    }


def paired_grouped_bootstrap_test(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_baseline: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Whole-chemical-system cluster bootstrap sensitivity test: delta = model - baseline."""
    uniq_groups = sorted(set(str(g) for g in groups))
    n_g = len(uniq_groups)
    grp_arr = np.asarray([str(g) for g in groups])
    grp_to_idxs = [np.where(grp_arr == g)[0] for g in uniq_groups]

    ae_m = np.abs(y_true - pred_model)
    ae_b = np.abs(y_true - pred_baseline)
    rng = np.random.default_rng(seed)

    d_mae = np.empty(n_boot, dtype=np.float64)
    d_sp = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_g, size=n_g)
        b_idx = np.concatenate([grp_to_idxs[int(c)] for c in chosen])
        d_mae[b] = float((ae_m[b_idx] - ae_b[b_idx]).mean())
        sp_m = float(spearmanr(y_true[b_idx], pred_model[b_idx]).statistic) if np.std(pred_model[b_idx]) > 1e-12 else 0.0
        sp_b = float(spearmanr(y_true[b_idx], pred_baseline[b_idx]).statistic) if np.std(pred_baseline[b_idx]) > 1e-12 else 0.0
        d_sp[b] = sp_m - sp_b

    p_mae_2s = float(2.0 * min(np.mean(d_mae >= 0.0), np.mean(d_mae <= 0.0)))
    p_sp_2s = float(2.0 * min(np.mean(d_sp <= 0.0), np.mean(d_sp >= 0.0)))
    return {
        "n_chemsys_groups": int(n_g),
        "delta_mae_grouped_ci_lo": float(np.percentile(d_mae, 2.5)),
        "delta_mae_grouped_ci_hi": float(np.percentile(d_mae, 97.5)),
        "p_mae_grouped_two_sided": max(p_mae_2s, 1.0 / n_boot),
        "p_spearman_grouped_two_sided": max(p_sp_2s, 1.0 / n_boot),
    }


# ---------------------------------------------------------------------------
# Strict Fold Generators (with runtime zero-leakage assertions)
# ---------------------------------------------------------------------------

def get_strict_prototype_ood_splits(df: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """8-Fold Prototype-OOD splits: excludes BOTH held-out prototype family AND any shared chemsys."""
    splits = []
    for f in sorted(df["fold_prototype_8"].dropna().unique()):
        te_mask = (df["fold_prototype_8"] == f).values
        te_protos = set(df.loc[te_mask, "prototype_family"])
        te_chems = set(df.loc[te_mask, "chemsys"])
        tr_mask = (
            (~te_mask)
            & (~df["prototype_family"].isin(te_protos))
            & (~df["chemsys"].isin(te_chems))
        ).values
        assert len(set(df.loc[tr_mask, "prototype_family"]) & te_protos) == 0
        assert len(set(df.loc[tr_mask, "chemsys"]) & te_chems) == 0
        splits.append((f"proto_fold_{int(f)}", np.where(tr_mask)[0], np.where(te_mask)[0]))
    return splits


def get_chemsys_ood_splits(df: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """5-Fold Chemical-System Grouped splits (zero chemsys overlap)."""
    splits = []
    for f in sorted(df["fold_chemsys_5"].dropna().unique()):
        te_mask = (df["fold_chemsys_5"] == f).values
        tr_mask = ~te_mask
        assert len(set(df.loc[tr_mask, "chemsys"]) & set(df.loc[te_mask, "chemsys"])) == 0
        splits.append((f"chemsys_fold_{int(f)}", np.where(tr_mask)[0], np.where(te_mask)[0]))
    return splits


def get_structure_matcher_ood_splits(df: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """8-Fold StructureMatcher+Prototype+Chemsys OOD splits.

    Excludes from every training fold any crystal sharing:
      1. the held-out `sm_prototype_group` (union of heuristic prototype families and
         pymatgen StructureMatcher(ltol=0.15, stol=0.20, angle_tol=4).fit_anonymous edges),
      2. any held-out `prototype_family`, OR
      3. any held-out `chemsys`.
    """
    splits = []
    for f in sorted(df["fold_sm_prototype_8"].dropna().unique()):
        te_mask = (df["fold_sm_prototype_8"] == f).values
        te_sm = set(df.loc[te_mask, "sm_prototype_group"])
        te_protos = set(df.loc[te_mask, "prototype_family"])
        te_chems = set(df.loc[te_mask, "chemsys"])
        tr_mask = (
            (~te_mask)
            & (~df["sm_prototype_group"].isin(te_sm))
            & (~df["prototype_family"].isin(te_protos))
            & (~df["chemsys"].isin(te_chems))
        ).values
        assert len(set(df.loc[tr_mask, "sm_prototype_group"]) & te_sm) == 0
        assert len(set(df.loc[tr_mask, "prototype_family"]) & te_protos) == 0
        assert len(set(df.loc[tr_mask, "chemsys"]) & te_chems) == 0
        splits.append((f"sm_proto_fold_{int(f)}", np.where(tr_mask)[0], np.where(te_mask)[0]))
    return splits


def get_official_obelix_split(df: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    tr_idx = np.where((df["official_obelix_split"] == "train").values)[0]
    te_idx = np.where((df["official_obelix_split"] == "test").values)[0]
    return [("official_obelix", tr_idx, te_idx)]


# ---------------------------------------------------------------------------
# Feature Matrix Assembly & Model Heads
# ---------------------------------------------------------------------------

def load_all_features() -> Dict[str, object]:
    proc_dir = resolve_data_dir(BASE_DIR) / "processed"
    meta = pd.read_csv(proc_dir / "obelix_cif_321.csv")
    phys = pd.read_parquet(proc_dir / "obelix_physics_features.parquet")
    mag = pd.read_parquet(proc_dir / "obelix_magpie_features.parquet")
    chg_s = pd.read_parquet(proc_dir / "obelix_chgnet_scalars.parquet")
    mace_s = pd.read_parquet(proc_dir / "obelix_mace_scalars.parquet")

    chg_e = np.load(proc_dir / "obelix_chgnet_embeddings.npz", allow_pickle=True)
    mace_e = np.load(proc_dir / "obelix_mace_embeddings.npz", allow_pickle=True)

    ids = meta["id"].astype(str).tolist()
    phys = phys.set_index("id").loc[ids].reset_index()
    mag = mag.set_index("id").loc[ids].reset_index()
    chg_s = chg_s.set_index("id").loc[ids].reset_index()
    mace_s = mace_s.set_index("id").loc[ids].reset_index()

    chg_id_map = {str(k): i for i, k in enumerate(chg_e["ids"])}
    chg_ord = [chg_id_map[i] for i in ids]
    mace_id_map = {str(k): i for i, k in enumerate(mace_e["ids"])}
    mace_ord = [mace_id_map[i] for i in ids]

    phys_cols = [c for c in phys.columns if c != "id"]
    inv_phys_cols = [c for c in phys_cols if c not in EXTENSIVE_OR_IDENTITY_COLS]
    mag_cols = [c for c in mag.columns if c != "id"]

    return {
        "meta": meta,
        "X_phys": phys[phys_cols].values.astype(np.float64),
        "phys_cols": phys_cols,
        "X_phys_inv": phys[inv_phys_cols].values.astype(np.float64),
        "inv_phys_cols": inv_phys_cols,
        "X_mag": mag[mag_cols].values.astype(np.float64),
        "mag_cols": mag_cols,
        "X_chg_s": chg_s[INVARIANT_CHGNET_SCALARS].values.astype(np.float64),
        "chg_s_cols": INVARIANT_CHGNET_SCALARS,
        "X_mace_s": mace_s[INVARIANT_MACE_SCALARS].values.astype(np.float64),
        "mace_s_cols": INVARIANT_MACE_SCALARS,
        "E_chg": np.hstack(
            [
                chg_e["chgnet_crystal_fea"][chg_ord],
                chg_e["chgnet_li_fea"][chg_ord],
                chg_e["chgnet_anion_fea"][chg_ord],
            ]
        ).astype(np.float64),
        "E_mace": np.hstack(
            [
                mace_e["mace_crystal_desc"][mace_ord],
                mace_e["mace_li_desc"][mace_ord],
                mace_e["mace_anion_desc"][mace_ord],
            ]
        ).astype(np.float64),
    }


def _fit_embedding_head(
    E_tr: np.ndarray,
    y_tr: np.ndarray,
    E_te: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    Xtr = scl.fit_transform(imp.fit_transform(E_tr))
    Xte = scl.transform(imp.transform(E_te))

    ridge = RidgeCV(alphas=np.logspace(0, 5, 25)).fit(Xtr, y_tr)
    p_ridge = ridge.predict(Xte)

    n_comp = min(24, Xtr.shape[0] - 2, Xtr.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    Ztr = pca.fit_transform(Xtr)
    Zte = pca.transform(Xte)
    svr = SVR(kernel="rbf", C=2.0, epsilon=0.25, gamma="scale").fit(Ztr, y_tr)
    return p_ridge, svr.predict(Zte)


def _fit_regularized_physics_head(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Prototype-invariant strongly regularized ensemble: RBF-SVR + shallow depth-3 CatBoost + Huber/ET."""
    from catboost import CatBoostRegressor

    imp = SimpleImputer(strategy="median")
    Xtr_i = imp.fit_transform(X_tr)
    Xte_i = imp.transform(X_te)

    scl = RobustScaler()
    Xtr_s = np.clip(scl.fit_transform(Xtr_i), -6.0, 6.0)
    Xte_s = np.clip(scl.transform(Xte_i), -6.0, 6.0)

    # 1. Smooth kernel SVR (strong OOD extrapolation across unseen structural prototypes)
    svr = SVR(kernel="rbf", C=1.6, epsilon=0.20, gamma="scale").fit(Xtr_s, y_tr)
    p_svr = svr.predict(Xte_s)

    # 2. Shallow heavily regularized CatBoost (depth=3, L2=15 captures nonlinear interactions without memorizing prototypes)
    cb = CatBoostRegressor(
        iterations=320,
        learning_rate=0.03,
        depth=3,
        l2_leaf_reg=15.0,
        subsample=0.80,
        random_seed=seed,
        thread_count=4,
        verbose=False,
    )
    cb.fit(Xtr_i, y_tr)
    p_cb = cb.predict(Xte_i)

    # 3. Low-variance regularized ExtraTrees (min_samples_leaf=4 prevents single-prototype leaf splits)
    et = ExtraTreesRegressor(
        n_estimators=300,
        max_features=0.50,
        min_samples_leaf=4,
        random_state=seed,
        n_jobs=4,
    )
    et.fit(Xtr_i, y_tr)
    p_et = et.predict(Xte_i)

    # 4. Robust L1/L2 Huber linear physics anchor
    hb = HuberRegressor(alpha=15.0, max_iter=500).fit(Xtr_s, y_tr)
    p_hb = hb.predict(Xte_s)

    return 0.40 * p_svr + 0.30 * p_cb + 0.15 * p_et + 0.15 * p_hb


def fit_predict_model(
    model_name: str,
    data: Dict[str, object],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    y: np.ndarray,
    graphs: Optional[List[CrystalGraph]] = None,
    seed: int = 42,
) -> np.ndarray:
    """Train specified model strictly on tr_idx and predict on te_idx (ZERO leakage)."""
    X_phys_inv = data["X_phys_inv"]
    X_mag = data["X_mag"]
    X_chg_s = data["X_chg_s"]
    X_mace_s = data["X_mace_s"]
    E_chg = data["E_chg"]
    E_mace = data["E_mace"]
    y_tr = y[tr_idx]

    if model_name == "ZeroShot_Physics_Formula":
        j = data["phys_cols"].index("disorder_x_inv_ea3d")
        score_tr = data["X_phys"][tr_idx, j]
        score_te = data["X_phys"][te_idx, j]
        slope, intercept = np.polyfit(score_tr, y_tr, 1)
        return slope * score_te + intercept

    if model_name == "Baseline_Magpie_RF":
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X_mag[tr_idx])
        Xte = imp.transform(X_mag[te_idx])
        return RandomForestRegressor(
            n_estimators=350, min_samples_leaf=2, random_state=seed, n_jobs=4
        ).fit(Xtr, y_tr).predict(Xte)

    if model_name == "Baseline_Magpie_CatBoost":
        from catboost import CatBoostRegressor

        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X_mag[tr_idx])
        Xte = imp.transform(X_mag[te_idx])
        return CatBoostRegressor(
            iterations=400, learning_rate=0.035, depth=5, l2_leaf_reg=6.0,
            random_seed=seed, thread_count=4, verbose=False,
        ).fit(Xtr, y_tr).predict(Xte)

    if model_name == "Baseline_CGCNN_3D":
        try:
            from .cgcnn_baseline import fit_predict_cgcnn
        except ImportError:
            from cgcnn_baseline import fit_predict_cgcnn

        assert graphs is not None
        return fit_predict_cgcnn(
            [graphs[i] for i in tr_idx], y_tr, [graphs[i] for i in te_idx], seed=seed
        )

    if model_name == "Baseline_Pure_CHGNet":
        p_rg, p_svr = _fit_embedding_head(E_chg[tr_idx], y_tr, E_chg[te_idx], seed=seed)
        p_s = _fit_regularized_physics_head(X_chg_s[tr_idx], y_tr, X_chg_s[te_idx], seed=seed)
        return 0.40 * p_s + 0.35 * p_svr + 0.25 * p_rg

    if model_name == "Baseline_Pure_MACE_MP0":
        p_rg, p_svr = _fit_embedding_head(E_mace[tr_idx], y_tr, E_mace[te_idx], seed=seed)
        p_s = _fit_regularized_physics_head(X_mace_s[tr_idx], y_tr, X_mace_s[te_idx], seed=seed)
        return 0.40 * p_s + 0.35 * p_svr + 0.25 * p_rg

    if model_name == "Baseline_Dual_MLIP":
        p_c = fit_predict_model("Baseline_Pure_CHGNet", data, tr_idx, te_idx, y, graphs=graphs, seed=seed)
        p_m = fit_predict_model("Baseline_Pure_MACE_MP0", data, tr_idx, te_idx, y, graphs=graphs, seed=seed)
        return 0.50 * p_c + 0.50 * p_m

    if model_name == "Ablation_Naive_HighDim_Fusion":
        # Naive concatenation of physics + high-dim MLIP manifold (demonstrates prototype covariate shift!)
        p_p = _fit_regularized_physics_head(X_phys_inv[tr_idx], y_tr, X_phys_inv[te_idx], seed=seed)
        p_c_rg, p_c_sv = _fit_embedding_head(E_chg[tr_idx], y_tr, E_chg[te_idx], seed=seed)
        p_m_rg, p_m_sv = _fit_embedding_head(E_mace[tr_idx], y_tr, E_mace[te_idx], seed=seed)
        return 0.50 * p_p + 0.125 * p_c_rg + 0.125 * p_c_sv + 0.125 * p_m_rg + 0.125 * p_m_sv

    if model_name == "Ablation_Physics_Only":
        # Pure First-Principles 3D Crystal-Transport Physics (Rust BVSE + Bottlenecks + Madelung + Disorder + Polarizability)
        return _fit_regularized_physics_head(X_phys_inv[tr_idx], y_tr, X_phys_inv[te_idx], seed=seed)

    if model_name == "PhysMLIP_Invariant_Fusion":
        # Flagship: Intensive 3D Crystal-Transport Physics + Prototype-Invariant CHGNet/MACE Site-Energy Physics
        X_mlip_inv = np.hstack([X_chg_s, X_mace_s])
        X_joint = np.hstack([X_phys_inv, X_mlip_inv])
        p_joint = _fit_regularized_physics_head(X_joint[tr_idx], y_tr, X_joint[te_idx], seed=seed)
        # Also include a gently regularized 4-component PCA summary of CHGNet Li-site embedding (in-fold only!)
        imp_c, scl_c = SimpleImputer(strategy="median"), StandardScaler()
        Ec_tr = scl_c.fit_transform(imp_c.fit_transform(E_chg[tr_idx, 64:128]))  # Li-site CHGNet fea only
        Ec_te = scl_c.transform(imp_c.transform(E_chg[te_idx, 64:128]))
        pca_li = PCA(n_components=4, random_state=seed)
        Zli_tr, Zli_te = pca_li.fit_transform(Ec_tr), pca_li.transform(Ec_te)
        X_joint_li = np.hstack([X_joint[tr_idx], Zli_tr])
        X_joint_li_te = np.hstack([X_joint[te_idx], Zli_te])
        p_joint_li = _fit_regularized_physics_head(X_joint_li, y_tr, X_joint_li_te, seed=seed + 13)
        return 0.65 * p_joint + 0.35 * p_joint_li

    if model_name == "PhysMLIP_Fusion_plus_Magpie":
        p_core = fit_predict_model("PhysMLIP_Invariant_Fusion", data, tr_idx, te_idx, y, graphs=graphs, seed=seed)
        X_full = np.hstack([X_phys_inv, X_chg_s, X_mace_s, X_mag])
        p_full = _fit_regularized_physics_head(X_full[tr_idx], y_tr, X_full[te_idx], seed=seed + 29)
        return 0.70 * p_core + 0.30 * p_full

    raise ValueError(f"Unknown model: {model_name}")


def evaluate_suite_on_splits(
    model_names: List[str],
    data: Dict[str, object],
    splits: List[Tuple[str, np.ndarray, np.ndarray]],
    y: np.ndarray,
    valid_mask: np.ndarray,
    graphs: List[CrystalGraph],
    is_super_1e4: Optional[np.ndarray] = None,
    is_super_1e3: Optional[np.ndarray] = None,
    n_boot: int = 5000,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    oof_preds: Dict[str, np.ndarray] = {m: np.full(len(y), np.nan) for m in model_names}

    for m in model_names:
        t0 = time.time()
        for fold_i, (_, tr_all, te_all) in enumerate(splits):
            tr_idx = np.array([i for i in tr_all if valid_mask[i]], dtype=int)
            te_idx = np.array([i for i in te_all if valid_mask[i]], dtype=int)
            if len(te_idx) == 0 or len(tr_idx) < 10:
                continue
            oof_preds[m][te_idx] = fit_predict_model(
                m, data, tr_idx, te_idx, y, graphs=graphs, seed=42 + fold_i
            )
        eval_mask = valid_mask & np.isfinite(oof_preds[m])
        mq = compute_metrics(
            y[eval_mask],
            oof_preds[m][eval_mask],
            is_super_1e4[eval_mask] if is_super_1e4 is not None else None,
            is_super_1e3[eval_mask] if is_super_1e3 is not None else None,
        )
        print(
            f"  {m:30s} | n={eval_mask.sum():3d} | MAE={mq['mae']:.3f} | "
            f"RMSE={mq['rmse']:.3f} | rho={mq['spearman']:+.3f} | R2={mq['r2']:+.3f}"
            + (f" | AUROC={mq['auroc_1e4']:.3f}" if "auroc_1e4" in mq else "")
            + f" ({time.time() - t0:.1f}s)",
            flush=True,
        )

    rows = []
    for m in model_names:
        eval_mask = valid_mask & np.isfinite(oof_preds[m])
        stats = bootstrap_metrics_ci(
            y[eval_mask],
            oof_preds[m][eval_mask],
            is_super_1e4[eval_mask] if is_super_1e4 is not None else None,
            is_super_1e3[eval_mask] if is_super_1e3 is not None else None,
            n_boot=n_boot,
            seed=2026,
        )
        rows.append({"model": m, "n_eval": int(eval_mask.sum()), **stats})

    res_df = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    return res_df, oof_preds


def run_all_benchmarks(
    ea_and_bootstrap_only: bool = False,
    structure_matcher_sensitivity: bool = False,
) -> None:
    import torch

    try:
        from .cgcnn_baseline import structure_to_crystal_graph
    except ImportError:
        from cgcnn_baseline import structure_to_crystal_graph

    torch.set_num_threads(4)
    data_dir = resolve_data_dir(BASE_DIR)
    proc_dir = data_dir / "processed"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all_features()
    meta: pd.DataFrame = data["meta"]

    graph_cache = proc_dir / "obelix_cgcnn_graphs.pt"
    if graph_cache.exists():
        graphs = torch.load(graph_cache, weights_only=False)
        print(f"Loaded {len(graphs)} cached 3D crystal graphs for CGCNN baseline.", flush=True)
    else:
        print("Building periodic 3D crystal graphs for CGCNN baseline (321 CIFs)...", flush=True)
        graphs = [
            structure_to_crystal_graph(
                make_collision_free_ordered_structure(
                    Structure.from_file(resolve_cif_path(rel, BASE_DIR, data_dir))
                )
            )
            for rel in meta["cif_rel_path"]
        ]
        torch.save(graphs, graph_cache)

    model_ladder = [
        "ZeroShot_Physics_Formula",
        "Baseline_Magpie_RF",
        "Baseline_Magpie_CatBoost",
        "Baseline_CGCNN_3D",
        "Baseline_Pure_CHGNet",
        "Baseline_Pure_MACE_MP0",
        "Baseline_Dual_MLIP",
        "Ablation_Naive_HighDim_Fusion",
        "Ablation_Physics_Only",
        "PhysMLIP_Invariant_Fusion",
        "PhysMLIP_Fusion_plus_Magpie",
    ]

    proto_splits = get_strict_prototype_ood_splits(meta)
    chem_splits = get_chemsys_ood_splits(meta)
    official_splits = get_official_obelix_split(meta)

    y_exact = meta["log10_sigma_exact"].values.astype(np.float64)
    y_std = meta["log10_sigma_std"].values.astype(np.float64)
    y_ea = meta["ea_exp_ev"].values.astype(np.float64)
    sup4 = meta["is_superionic_1e4"].values.astype(int)
    sup3 = meta["is_superionic_1e3"].values.astype(int)

    mask_unc = (meta["is_censored"] == 0).values
    mask_all = np.ones(len(meta), dtype=bool)
    mask_ea = np.isfinite(y_ea)
    n_ea = int(mask_ea.sum())

    if ea_and_bootstrap_only and (RESULTS_DIR / "oof_predictions_all_regimes.csv").exists():
        print("\n=== Loading frozen conductivity OOF predictions (1A, 1B, 2A) ===", flush=True)
        prev_oof = pd.read_csv(RESULTS_DIR / "oof_predictions_all_regimes.csv")
        assert (prev_oof["id"].astype(str).values == meta["id"].astype(str).values).all()
        oof_p_unc = {m: prev_oof[f"pred_proto_unc_{m}"].values.astype(np.float64) for m in model_ladder}
        oof_p_all = {m: prev_oof[f"pred_proto_full_{m}"].values.astype(np.float64) for m in model_ladder}
        oof_c_unc = {m: prev_oof[f"pred_chemsys_unc_{m}"].values.astype(np.float64) for m in model_ladder}
        if f"pred_chemsys_full_{model_ladder[0]}" in prev_oof.columns:
            oof_c_all = {m: prev_oof[f"pred_chemsys_full_{m}"].values.astype(np.float64) for m in model_ladder}
        else:
            print("\n=== [2B] Reconstructing 5-Fold Chemsys-OOD Full321 OOF for grouped bootstrap ===", flush=True)
            _, oof_c_all = evaluate_suite_on_splits(
                model_ladder, data, chem_splits, y_std, mask_all, graphs, sup4, sup3
            )
    else:
        print("\n=== [1A] 8-Fold Strict Prototype+Chemsys OOD CV (Uncensored Exact sigma_RT, n=285) ===", flush=True)
        res_p_unc, oof_p_unc = evaluate_suite_on_splits(
            model_ladder, data, proto_splits, y_exact, mask_unc, graphs, sup4, sup3
        )
        res_p_unc.to_csv(RESULTS_DIR / "benchmark_prototype_ood_uncensored.csv", index=False)

        print("\n=== [1B] 8-Fold Strict Prototype+Chemsys OOD CV (Full OBELiX n=321 + Superionic AUROC) ===", flush=True)
        res_p_all, oof_p_all = evaluate_suite_on_splits(
            model_ladder, data, proto_splits, y_std, mask_all, graphs, sup4, sup3
        )
        res_p_all.to_csv(RESULTS_DIR / "benchmark_prototype_ood_full321.csv", index=False)

        print("\n=== [2A] 5-Fold Chemsys-OOD CV (Uncensored Exact sigma_RT, n=285) ===", flush=True)
        res_c_unc, oof_c_unc = evaluate_suite_on_splits(
            model_ladder, data, chem_splits, y_exact, mask_unc, graphs, sup4, sup3
        )
        res_c_unc.to_csv(RESULTS_DIR / "benchmark_chemsys_ood_uncensored.csv", index=False)

        print("\n=== [2B] 5-Fold Chemsys-OOD CV (Full OBELiX n=321 + Superionic AUROC) ===", flush=True)
        res_c_all, oof_c_all = evaluate_suite_on_splits(
            model_ladder, data, chem_splits, y_std, mask_all, graphs, sup4, sup3
        )
        res_c_all.to_csv(RESULTS_DIR / "benchmark_chemsys_ood_full321.csv", index=False)

        print("\n=== [3] Official OBELiX Literature Split (254 train -> 67 test CIFs) ===", flush=True)
        res_off, oof_off = evaluate_suite_on_splits(
            model_ladder, data, official_splits, y_std, mask_all, graphs, sup4, sup3
        )
        res_off.to_csv(RESULTS_DIR / "benchmark_official_obelix_split.csv", index=False)

    print(f"\n=== [4A] Experimental Activation Energy Ea (eV) — Strict Prototype-OOD CV (n={n_ea}) ===", flush=True)
    res_ea_p, oof_ea_p = evaluate_suite_on_splits(
        model_ladder, data, proto_splits, y_ea, mask_ea, graphs
    )
    res_ea_p.to_csv(RESULTS_DIR / "benchmark_ea_prototype_ood.csv", index=False)

    print(f"\n=== [4B] Experimental Activation Energy Ea (eV) — Chemsys-OOD CV (n={n_ea}) ===", flush=True)
    res_ea_c, oof_ea_c = evaluate_suite_on_splits(
        model_ladder, data, chem_splits, y_ea, mask_ea, graphs
    )
    res_ea_c.to_csv(RESULTS_DIR / "benchmark_ea_chemsys_ood.csv", index=False)

    # 5. Paired 5,000-Bootstrap Significance Tests (+ Whole-Chemsys Grouped Sensitivity)
    flagship = "PhysMLIP_Invariant_Fusion"
    chemsys_arr = meta["chemsys"].astype(str).values
    paired_rows = []
    for regime_label, y_vec, mask_vec, oof_dict in [
        ("Prototype_OOD_Unc285", y_exact, mask_unc, oof_p_unc),
        ("Prototype_OOD_Full321", y_std, mask_all, oof_p_all),
        ("Chemsys_OOD_Unc285", y_exact, mask_unc, oof_c_unc),
        ("Chemsys_OOD_Full321", y_std, mask_all, oof_c_all),
        (f"Ea_Prototype_OOD_{n_ea}", y_ea, mask_ea, oof_ea_p),
        (f"Ea_Chemsys_OOD_{n_ea}", y_ea, mask_ea, oof_ea_c),
    ]:
        for comp_model in [
            "ZeroShot_Physics_Formula",
            "Baseline_Magpie_RF",
            "Baseline_Magpie_CatBoost",
            "Baseline_CGCNN_3D",
            "Baseline_Pure_CHGNet",
            "Baseline_Pure_MACE_MP0",
            "Baseline_Dual_MLIP",
            "Ablation_Naive_HighDim_Fusion",
            "Ablation_Physics_Only",
        ]:
            m_ok = mask_vec & np.isfinite(oof_dict[flagship]) & np.isfinite(oof_dict[comp_model])
            pt = paired_bootstrap_test(
                y_vec[m_ok], oof_dict[flagship][m_ok], oof_dict[comp_model][m_ok], n_boot=5000, seed=2026
            )
            gt = paired_grouped_bootstrap_test(
                y_vec[m_ok],
                oof_dict[flagship][m_ok],
                oof_dict[comp_model][m_ok],
                chemsys_arr[m_ok],
                n_boot=5000,
                seed=2026,
            )
            paired_rows.append(
                {
                    "regime": regime_label,
                    "model": flagship,
                    "vs_baseline": comp_model,
                    "n_eval": int(m_ok.sum()),
                    **pt,
                    **gt,
                }
            )
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(RESULTS_DIR / "paired_bootstrap_tests.csv", index=False)

    # 6. Per-Prototype & Non-Sulfide OOD Breakdown
    if not ea_and_bootstrap_only:
        per_proto_rows = []
        key_models = [
            "Baseline_Magpie_CatBoost",
            "Baseline_CGCNN_3D",
            "Baseline_Pure_CHGNet",
            "Ablation_Physics_Only",
            "PhysMLIP_Invariant_Fusion",
        ]
        subgroups = [
            ("ALL_NON_SULFIDE_UNC", (meta["is_non_sulfide"] == 1).values & mask_unc, y_exact, oof_p_unc),
            ("ALL_NON_SULFIDE_FULL", (meta["is_non_sulfide"] == 1).values, y_std, oof_p_all),
            ("HALIDE_AND_OXYHALIDE", meta["anion_class"].isin(["halide", "oxyhalide"]).values & mask_unc, y_exact, oof_p_unc),
            ("SULFIDE_CHALCOGENIDE", (meta["is_non_sulfide"] == 0).values & mask_unc, y_exact, oof_p_unc),
        ]
        for pf in ["garnet", "nasicon", "perovskite", "halide", "oxide_other", "phosphate_poly", "argyrodite", "lgps", "thio_lisicon", "lisicon"]:
            subgroups.append((f"proto:{pf}", (meta["prototype_family"] == pf).values & mask_unc, y_exact, oof_p_unc))

        for sg_name, sg_mask, y_vec, oof_dict in subgroups:
            if sg_mask.sum() < 5:
                continue
            row = {"subgroup": sg_name, "n": int(sg_mask.sum())}
            for km in key_models:
                yt = y_vec[sg_mask]
                yp = oof_dict[km][sg_mask]
                row[f"{km}_mae"] = float(mean_absolute_error(yt, yp))
                row[f"{km}_spearman"] = float(spearmanr(yt, yp).statistic) if np.std(yt) > 1e-8 else np.nan
            per_proto_rows.append(row)
        pd.DataFrame(per_proto_rows).to_csv(RESULTS_DIR / "benchmark_per_prototype_breakdown.csv", index=False)

    # 7. Save full OOF predictions
    oof_out = meta[
        [
            "id", "reduced_composition", "chemsys", "anion_class", "is_non_sulfide",
            "prototype_family", "fold_prototype_8", "fold_chemsys_5",
            "is_censored", "log10_sigma_exact", "log10_sigma_std", "is_superionic_1e4", "ea_exp_ev",
        ]
    ].copy()
    for m in model_ladder:
        oof_out[f"pred_proto_unc_{m}"] = oof_p_unc[m]
        oof_out[f"pred_proto_full_{m}"] = oof_p_all[m]
        oof_out[f"pred_chemsys_unc_{m}"] = oof_c_unc[m]
        oof_out[f"pred_chemsys_full_{m}"] = oof_c_all[m]
        oof_out[f"pred_ea_proto_{m}"] = oof_ea_p[m]
        oof_out[f"pred_ea_chemsys_{m}"] = oof_ea_c[m]
    oof_out.to_csv(RESULTS_DIR / "oof_predictions_all_regimes.csv", index=False)

    show_cols = [
        "vs_baseline", "delta_mae", "delta_mae_ci_lo", "delta_mae_ci_hi",
        "p_mae_two_sided", "p_mae_grouped_two_sided", "delta_spearman", "p_spearman_two_sided",
    ]
    print("\n=== PAIRED 5,000-BOOTSTRAP TESTS: PhysMLIP_Invariant_Fusion vs Baselines (Prototype-OOD Unc285) ===")
    print(paired_df[paired_df["regime"] == "Prototype_OOD_Unc285"][show_cols].to_string(index=False))

    print("\n=== PAIRED 5,000-BOOTSTRAP TESTS: PhysMLIP_Invariant_Fusion vs Baselines (Chemsys-OOD Unc285) ===")
    print(paired_df[paired_df["regime"] == "Chemsys_OOD_Unc285"][show_cols].to_string(index=False))

    print(f"\n=== PAIRED 5,000-BOOTSTRAP TESTS: PhysMLIP_Invariant_Fusion vs Baselines (Ea_Prototype_OOD_{n_ea}) ===")
    print(paired_df[paired_df["regime"] == f"Ea_Prototype_OOD_{n_ea}"][show_cols].to_string(index=False))

    if structure_matcher_sensitivity:
        run_structure_matcher_sensitivity(data=data, graphs=graphs, model_ladder=model_ladder)


def run_structure_matcher_sensitivity(
    data: Optional[Dict[str, object]] = None,
    graphs: Optional[List[CrystalGraph]] = None,
    model_ladder: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Run 8-fold StructureMatcher-grouped + prototype + chemsys OOD sensitivity across sigma_RT & Ea."""
    import torch

    try:
        from .cgcnn_baseline import structure_to_crystal_graph
    except ImportError:
        from cgcnn_baseline import structure_to_crystal_graph

    torch.set_num_threads(4)
    data_dir = resolve_data_dir(BASE_DIR)
    proc_dir = data_dir / "processed"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if data is None:
        data = load_all_features()
    meta: pd.DataFrame = data["meta"]
    if graphs is None:
        graph_cache = proc_dir / "obelix_cgcnn_graphs.pt"
        if graph_cache.exists():
            graphs = torch.load(graph_cache, weights_only=False)
        else:
            graphs = [
                structure_to_crystal_graph(
                    make_collision_free_ordered_structure(
                        Structure.from_file(resolve_cif_path(rel, BASE_DIR, data_dir))
                    )
                )
                for rel in meta["cif_rel_path"]
            ]
            torch.save(graphs, graph_cache)
    if model_ladder is None:
        model_ladder = [
            "ZeroShot_Physics_Formula",
            "Baseline_Magpie_RF",
            "Baseline_Magpie_CatBoost",
            "Baseline_CGCNN_3D",
            "Baseline_Pure_CHGNet",
            "Baseline_Pure_MACE_MP0",
            "Baseline_Dual_MLIP",
            "Ablation_Naive_HighDim_Fusion",
            "Ablation_Physics_Only",
            "PhysMLIP_Invariant_Fusion",
            "PhysMLIP_Fusion_plus_Magpie",
        ]

    sm_splits = get_structure_matcher_ood_splits(meta)
    y_exact = meta["log10_sigma_exact"].values.astype(np.float64)
    y_std = meta["log10_sigma_std"].values.astype(np.float64)
    y_ea = meta["ea_exp_ev"].values.astype(np.float64)
    sup4 = meta["is_superionic_1e4"].values.astype(int)
    sup3 = meta["is_superionic_1e3"].values.astype(int)
    mask_unc = (meta["is_censored"] == 0).values
    mask_all = np.ones(len(meta), dtype=bool)
    mask_ea = np.isfinite(y_ea)
    n_ea = int(mask_ea.sum())

    print("\n=== [SM-1A] 8-Fold StructureMatcher-Grouped OOD Sensitivity (Uncensored sigma_RT, n=285) ===", flush=True)
    res_sm_unc, oof_sm_unc = evaluate_suite_on_splits(
        model_ladder, data, sm_splits, y_exact, mask_unc, graphs, sup4, sup3
    )
    res_sm_unc.to_csv(RESULTS_DIR / "benchmark_structure_matcher_ood_uncensored.csv", index=False)

    print("\n=== [SM-1B] 8-Fold StructureMatcher-Grouped OOD Sensitivity (Full OBELiX n=321) ===", flush=True)
    res_sm_all, oof_sm_all = evaluate_suite_on_splits(
        model_ladder, data, sm_splits, y_std, mask_all, graphs, sup4, sup3
    )
    res_sm_all.to_csv(RESULTS_DIR / "benchmark_structure_matcher_ood_full321.csv", index=False)

    print(f"\n=== [SM-2] 8-Fold StructureMatcher-Grouped OOD Sensitivity (Conflict-Free Ea, n={n_ea}) ===", flush=True)
    res_sm_ea, oof_sm_ea = evaluate_suite_on_splits(
        model_ladder, data, sm_splits, y_ea, mask_ea, graphs
    )
    res_sm_ea.to_csv(RESULTS_DIR / "benchmark_structure_matcher_ood_ea.csv", index=False)

    # Paired & grouped bootstrap tests on StructureMatcher-grouped folds
    flagship = "PhysMLIP_Invariant_Fusion"
    chemsys_arr = meta["chemsys"].astype(str).values
    sm_paired_rows = []
    for reg, y_vec, mask_vec, oof_dict in [
        ("SM_Prototype_OOD_Unc285", y_exact, mask_unc, oof_sm_unc),
        (f"SM_Ea_OOD_{n_ea}", y_ea, mask_ea, oof_sm_ea),
    ]:
        for comp_model in [
            "Baseline_Magpie_RF",
            "Baseline_Magpie_CatBoost",
            "Baseline_CGCNN_3D",
            "Baseline_Pure_CHGNet",
            "Baseline_Pure_MACE_MP0",
            "Baseline_Dual_MLIP",
            "Ablation_Naive_HighDim_Fusion",
            "Ablation_Physics_Only",
        ]:
            m_ok = mask_vec & np.isfinite(oof_dict[flagship]) & np.isfinite(oof_dict[comp_model])
            pt = paired_bootstrap_test(
                y_vec[m_ok], oof_dict[flagship][m_ok], oof_dict[comp_model][m_ok], n_boot=5000, seed=2026
            )
            gt = paired_grouped_bootstrap_test(
                y_vec[m_ok], oof_dict[flagship][m_ok], oof_dict[comp_model][m_ok], chemsys_arr[m_ok], n_boot=5000, seed=2026
            )
            sm_paired_rows.append({"regime": reg, "model": flagship, "vs_baseline": comp_model, "n_eval": int(m_ok.sum()), **pt, **gt})
    pd.DataFrame(sm_paired_rows).to_csv(RESULTS_DIR / "paired_bootstrap_structure_matcher.csv", index=False)

    # Save StructureMatcher OOF predictions for independent verification
    sm_oof_df = meta[
        [
            "id", "reduced_composition", "chemsys", "prototype_family", "sm_prototype_group",
            "fold_sm_prototype_8", "is_censored", "log10_sigma_exact", "log10_sigma_std",
            "is_superionic_1e4", "ea_exp_ev",
        ]
    ].copy()
    for m in model_ladder:
        sm_oof_df[f"pred_sm_unc_{m}"] = oof_sm_unc[m]
        sm_oof_df[f"pred_sm_full_{m}"] = oof_sm_all[m]
        sm_oof_df[f"pred_sm_ea_{m}"] = oof_sm_ea[m]
    sm_oof_df.to_csv(RESULTS_DIR / "oof_predictions_structure_matcher.csv", index=False)

    # Compute fold-training-mean pooled R2 on SM splits
    y_fold_mean = np.full(len(meta), np.nan)
    for _, tr_all, te_all in sm_splits:
        tr_u = np.array([i for i in tr_all if mask_unc[i]], dtype=int)
        te_u = np.array([i for i in te_all if mask_unc[i]], dtype=int)
        y_fold_mean[te_u] = float(np.mean(y_exact[tr_u]))
    sm_fold_mean_r2 = float(r2_score(y_exact[mask_unc], y_fold_mean[mask_unc]))

    summary = {
        "n_sm_groups": int(meta["sm_prototype_group"].nunique()),
        "n_folds": len(sm_splits),
        "n_eval_unc": int(mask_unc.sum()),
        "n_eval_ea": n_ea,
        "sm_fold_train_mean_r2_unc285": sm_fold_mean_r2,
        "sigma_unc285": res_sm_unc.set_index("model")[["mae", "rmse", "spearman", "r2", "auroc_1e4"]].to_dict(orient="index"),
        "ea_clean": res_sm_ea.set_index("model")[["mae", "rmse", "spearman", "r2"]].to_dict(orient="index"),
    }
    with open(RESULTS_DIR / "structure_matcher_sensitivity_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ea-and-bootstrap-only",
        action="store_true",
        help="Re-run activation-energy OOD benchmarks and paired/grouped bootstrap tests while preserving frozen conductivity OOF predictions.",
    )
    parser.add_argument(
        "--structure-matcher-sensitivity",
        action="store_true",
        help="Run 8-fold StructureMatcher-grouped + prototype + chemsys OOD sensitivity across sigma_RT and Ea.",
    )
    parser.add_argument(
        "--structure-matcher-only",
        action="store_true",
        help="Run ONLY the 8-fold StructureMatcher-grouped OOD sensitivity analysis.",
    )
    args = parser.parse_args()
    if args.structure_matcher_only:
        run_structure_matcher_sensitivity()
    else:
        run_all_benchmarks(
            ea_and_bootstrap_only=args.ea_and_bootstrap_only,
            structure_matcher_sensitivity=args.structure_matcher_sensitivity,
        )
