"""Comprehensive scientific, physical, and zero-leakage test suite for Track #5."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Structure
from scipy.stats import spearmanr

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

import solid_electrolytes
from solid_electrolytes.benchmark_ood import get_chemsys_ood_splits, get_strict_prototype_ood_splits
from solid_electrolytes.mlip_features import make_collision_free_ordered_structure
from solid_electrolytes.stability_screen import audit_electrochemical_and_air_stability
from solid_electrolytes.transport_physics import RUST_BIN, SoftBVTables, extract_transport_physics_for_structures

PROC_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"


def test_package_public_api() -> None:
    assert solid_electrolytes.__version__ == "0.1.0"
    assert solid_electrolytes.canonical_chemsys("Li10GeP2S12") == "Ge-Li-P-S"
    res = solid_electrolytes.audit_electrochemical_and_air_stability("Li3YCl6", e_hull_ev=0.0, band_gap_ev=5.0)
    assert res["is_h2s_free"] == 1
    assert res["cathode_stable_4p2v"] == 1
    assert callable(solid_electrolytes.run_rust_bvse_batch)


def test_zero_leakage_splits() -> None:
    df = pd.read_csv(PROC_DIR / "obelix_cif_321.csv")
    assert len(df) == 321
    assert df["prototype_family"].isna().sum() == 0
    assert df["chemsys"].isna().sum() == 0

    proto_splits = get_strict_prototype_ood_splits(df)
    assert len(proto_splits) == 8
    covered = set()
    for fname, tr_idx, te_idx in proto_splits:
        assert len(set(tr_idx) & set(te_idx)) == 0
        tr_p = set(df.iloc[tr_idx]["prototype_family"])
        te_p = set(df.iloc[te_idx]["prototype_family"])
        tr_c = set(df.iloc[tr_idx]["chemsys"])
        te_c = set(df.iloc[te_idx]["chemsys"])
        assert len(tr_p & te_p) == 0, f"Prototype leakage in {fname}"
        assert len(tr_c & te_c) == 0, f"Chemsys leakage in {fname}"
        covered.update(te_idx.tolist())
    assert len(covered) == 321

    chem_splits = get_chemsys_ood_splits(df)
    assert len(chem_splits) == 5
    for fname, tr_idx, te_idx in chem_splits:
        tr_c = set(df.iloc[tr_idx]["chemsys"])
        te_c = set(df.iloc[te_idx]["chemsys"])
        assert len(tr_c & te_c) == 0, f"Chemsys leakage in {fname}"


def test_rust_bvse_percolation_monotonicity_and_zero_shot_physics() -> None:
    assert RUST_BIN.exists(), "Compiled Rust BVSE binary missing"
    phys = pd.read_parquet(PROC_DIR / "obelix_physics_features.parquet")
    meta = pd.read_csv(PROC_DIR / "obelix_cif_321.csv")
    assert len(phys) == 321
    assert int(phys.isna().sum().sum()) == 0

    # Exact mathematical ordering invariants for 1D/2D/3D percolation barriers & bottleneck radii
    assert np.all(phys["bvse_ea_1d_ev"] >= -1e-9)
    assert np.all(phys["bvse_ea_1d_ev"] <= phys["bvse_ea_2d_ev"] + 1e-9)
    assert np.all(phys["bvse_ea_2d_ev"] <= phys["bvse_ea_3d_ev"] + 1e-9)

    assert np.all(phys["bottleneck_r_3d_a"] <= phys["bottleneck_r_2d_a"] + 1e-9)
    assert np.all(phys["bottleneck_r_2d_a"] <= phys["bottleneck_r_1d_a"] + 1e-9)
    assert np.all(phys["bottleneck_r_1d_a"] <= phys["cavity_r_max_a"] + 1e-9)

    # Zero-shot physical signs against real experimental conductivity & activation energy
    m = meta.merge(phys, on="id")
    rho_bvse_sigma = float(spearmanr(m["bvse_ea_3d_ev"], m["log10_sigma_std"]).statistic)
    assert rho_bvse_sigma < -0.35, f"Expected negative BVSE barrier vs sigma correlation, got {rho_bvse_sigma}"

    ea_sub = m[m["ea_exp_ev"].notna()]
    rho_bvse_ea = float(spearmanr(ea_sub["bvse_ea_3d_ev"], ea_sub["ea_exp_ev"]).statistic)
    assert rho_bvse_ea > 0.35, f"Expected positive BVSE barrier vs experimental Ea, got {rho_bvse_ea}"


def test_rust_bvse_on_disordered_halide_and_bvlain_parity() -> None:
    # Disordered Li3InCl6 (de5) where standard BVlain fails
    s_de5 = Structure.from_file(BASE_DIR / "data/raw/obelix/cifs/all_randomized_cifs/de5.cif")
    assert not s_de5.is_ordered
    # Ordered LiAlCl4 (p81) for exact softBV reference parity (~0.39 eV)
    s_p81 = Structure.from_file(BASE_DIR / "data/raw/obelix/cifs/all_randomized_cifs/p81.cif")
    df = extract_transport_physics_for_structures(
        [("de5", s_de5, "Li3InCl6", 2.0), ("p81", s_p81, "LiAlCl4", 4.0)],
        resolution=0.22,
        r_cut=8.0,
        max_threads=2,
    )
    assert int(df.isna().sum().sum()) == 0
    row_p81 = df[df["id"] == "p81"].iloc[0]
    assert 0.30 <= row_p81["bvse_ea_3d_ev"] <= 0.48
    row_de5 = df[df["id"] == "de5"].iloc[0]
    assert 0.20 <= row_de5["bvse_ea_1d_ev"] <= 0.50


def test_collision_free_ordered_structure_for_mlip() -> None:
    for cid in ["de5", "etz", "ei3"]:
        s = Structure.from_file(BASE_DIR / f"data/raw/obelix/cifs/all_randomized_cifs/{cid}.cif")
        s_ord = make_collision_free_ordered_structure(s)
        assert s_ord.is_ordered
        dmat = s_ord.distance_matrix
        np.fill_diagonal(dmat, 99.0)
        assert float(np.min(dmat)) >= 1.05, f"Unphysical overlap detected in ordered {cid}"


def test_electrochemical_and_air_stability_screen() -> None:
    s_lgps = audit_electrochemical_and_air_stability("Li10GeP2S12")
    assert s_lgps["is_h2s_free"] == 0
    assert s_lgps["air_stability_tier"] == 0
    assert s_lgps["v_ox_vs_li"] <= 2.3

    s_lyc = audit_electrochemical_and_air_stability("Li3YCl6", e_hull_ev=0.0, band_gap_ev=5.0)
    assert s_lyc["is_h2s_free"] == 1
    assert s_lyc["v_ox_vs_li"] >= 4.2
    assert s_lyc["li_metal_compatible"] == 1
    assert s_lyc["thermo_stable_50mev"] == 1
    assert s_lyc["electronic_insulator_2ev"] == 1

    s_lic = audit_electrochemical_and_air_stability("Li3InCl6")
    assert s_lic["v_ox_vs_li"] >= 4.2
    assert s_lic["li_metal_compatible"] == 0  # In3+ reduces > 2.0 V vs Li/Li+


def test_laskowski_ea_join_zero_ambiguous_merges() -> None:
    import json

    meta = pd.read_csv(PROC_DIR / "obelix_cif_321.csv").set_index("id")
    audit = json.loads((PROC_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    ea_audit = audit["ea_join_audit_cif321"]
    assert ea_audit["matched_total"] == 202
    assert ea_audit["excluded_ambiguous_multi_ea"] == 1
    assert ea_audit["ambiguous_multi_energy_merges"] == 0
    assert int(meta["ea_exp_ev"].notna().sum()) == 202

    # Ensure legacy coarse join labels are completely removed
    sources = set(meta["ea_source"].dropna().unique())
    assert "laskowski_id_chemsys" not in sources
    assert "laskowski_icsd" not in sources

    # Verify previously corrupted multi-Ea records are cleanly resolved or excluded
    assert abs(float(meta.loc["uox", "ea_exp_ev"]) - 0.91) < 1e-6
    assert abs(float(meta.loc["tbu", "ea_exp_ev"]) - 1.02) < 1e-6
    assert abs(float(meta.loc["0o6", "ea_exp_ev"]) - 0.25) < 1e-6
    assert abs(float(meta.loc["ro9", "ea_exp_ev"]) - 0.62) < 1e-6
    assert abs(float(meta.loc["mdp", "ea_exp_ev"]) - 0.124) < 1e-6
    assert pd.isna(meta.loc["5bz", "ea_exp_ev"])

    # Verify paired bootstrap table has exact two-sided & grouped sensitivity columns
    pb = pd.read_csv(RESULTS_DIR / "paired_bootstrap_tests.csv")
    assert {"p_mae_two_sided", "p_spearman_two_sided", "p_mae_grouped_two_sided"}.issubset(set(pb.columns))
    row_cs = pb[(pb["regime"] == "Chemsys_OOD_Unc285") & (pb["vs_baseline"] == "Ablation_Physics_Only")].iloc[0]
    assert abs(float(row_cs["p_mae_two_sided"]) - 0.0304) < 1e-4
    assert abs(float(row_cs["p_mae_grouped_two_sided"]) - 0.0744) < 1e-4


def test_benchmark_and_candidate_results_integrity() -> None:
    required_files = [
        RESULTS_DIR / "benchmark_prototype_ood_uncensored.csv",
        RESULTS_DIR / "benchmark_prototype_ood_full321.csv",
        RESULTS_DIR / "benchmark_chemsys_ood_uncensored.csv",
        RESULTS_DIR / "benchmark_ea_prototype_ood.csv",
        RESULTS_DIR / "paired_bootstrap_tests.csv",
        RESULTS_DIR / "top_novel_nonsulfide_candidates.csv",
    ]
    for p in required_files:
        assert p.exists(), f"Missing deliverable artifact: {p}"
        df = pd.read_csv(p)
        assert len(df) > 0

    b_unc = pd.read_csv(RESULTS_DIR / "benchmark_prototype_ood_uncensored.csv")
    for _, r in b_unc.iterrows():
        assert r["mae_ci_lo"] <= r["mae"] <= r["mae_ci_hi"]
        assert r["rmse_ci_lo"] <= r["rmse"] <= r["rmse_ci_hi"]

    top_cands = pd.read_csv(RESULTS_DIR / "top_novel_nonsulfide_candidates.csv")
    assert (top_cands["in_obelix_train"] == 0).all()
    assert (top_cands["is_h2s_free"] == 1).all()
    assert (top_cands["e_hull_ev_atom"] <= 0.05).all()
    assert (top_cands["band_gap_ev"] >= 2.0).all()
    for rel in top_cands["cif_rel_path"]:
        assert (BASE_DIR / rel).exists(), f"Missing candidate CIF: {rel}"

    # Verify zero PII in README.md if present
    readme = BASE_DIR / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        forbidden_prefix = "/" + "Users" + "/"
        assert forbidden_prefix not in text, "PII absolute home path found in README.md"
