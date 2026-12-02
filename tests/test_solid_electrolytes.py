"""Comprehensive scientific, physical, provenance, and zero-leakage test suite."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Structure
from scipy.stats import spearmanr

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

try:
    import solid_electrolytes
    from solid_electrolytes.benchmark_ood import (
        get_chemsys_ood_splits,
        get_strict_prototype_ood_splits,
        get_structure_matcher_ood_splits,
    )
    from solid_electrolytes.mlip_features import make_collision_free_ordered_structure
    from solid_electrolytes.paths import resolve_data_dir, resolve_project_root
    from solid_electrolytes.stability_screen import audit_electrochemical_and_air_stability
    from solid_electrolytes.transport_physics import (
        RUST_BIN,
        SoftBVTables,
        extract_transport_physics_for_structures,
        find_rust_bvse_bin,
    )
    HAS_PACKAGE_NAMESPACE = True
except ImportError:
    from benchmark_ood import (
        get_chemsys_ood_splits,
        get_strict_prototype_ood_splits,
        get_structure_matcher_ood_splits,
    )
    from mlip_features import make_collision_free_ordered_structure
    from paths import resolve_data_dir, resolve_project_root
    from stability_screen import audit_electrochemical_and_air_stability
    from transport_physics import (
        RUST_BIN,
        SoftBVTables,
        extract_transport_physics_for_structures,
        find_rust_bvse_bin,
    )
    HAS_PACKAGE_NAMESPACE = False

RAW_OBELIX_DIR = BASE_DIR / "data" / "raw" / "obelix"
PROC_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"


def test_package_public_api_and_root_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    resolved_root = resolve_project_root(Path(__file__))
    assert (resolved_root / "data").is_dir()
    assert resolved_root == BASE_DIR

    custom_data = tmp_path / "custom_data"
    monkeypatch.setenv("SOLID_ELECTROLYTES_DATA_DIR", str(custom_data))
    assert resolve_data_dir(resolved_root) == custom_data.resolve()

    if HAS_PACKAGE_NAMESPACE:
        assert solid_electrolytes.__version__ == "0.1.0"
        assert solid_electrolytes.canonical_chemsys("Li10GeP2S12") == "Ge-Li-P-S"
        res = solid_electrolytes.audit_electrochemical_and_air_stability("Li3YCl6", e_hull_ev=0.0, band_gap_ev=5.0)
        assert res["is_h2s_free"] == 1
        assert res["cathode_stable_4p2v"] == 1
        assert callable(solid_electrolytes.run_rust_bvse_batch)


def test_pinned_raw_inputs_sha256() -> None:
    sha_file = RAW_OBELIX_DIR / "SHA256SUMS.txt"
    assert sha_file.exists(), "Missing data/raw/obelix/SHA256SUMS.txt"
    entries = [ln.strip().split() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) == 5
    for expected_hex, fname in entries:
        fpath = RAW_OBELIX_DIR / fname
        assert fpath.exists(), f"Missing pinned raw input: {fname}"
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == expected_hex


def test_zero_leakage_splits() -> None:
    df = pd.read_csv(PROC_DIR / "obelix_cif_321.csv")
    assert len(df) == 321
    assert df["prototype_family"].isna().sum() == 0
    assert df["chemsys"].isna().sum() == 0
    assert df["sm_prototype_group"].isna().sum() == 0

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

    sm_splits = get_structure_matcher_ood_splits(df)
    assert len(sm_splits) == 8
    sm_covered = set()
    for fname, tr_idx, te_idx in sm_splits:
        assert len(set(tr_idx) & set(te_idx)) == 0
        assert len(set(df.iloc[tr_idx]["sm_prototype_group"]) & set(df.iloc[te_idx]["sm_prototype_group"])) == 0
        assert len(set(df.iloc[tr_idx]["prototype_family"]) & set(df.iloc[te_idx]["prototype_family"])) == 0
        assert len(set(df.iloc[tr_idx]["chemsys"]) & set(df.iloc[te_idx]["chemsys"])) == 0
        sm_covered.update(te_idx.tolist())
    assert len(sm_covered) == 321

    # Verify Li3N (fft) and Li3P (11b) are placed in the SAME StructureMatcher fold
    df_idx = df.set_index("id")
    assert int(df_idx.loc["fft", "fold_sm_prototype_8"]) == int(df_idx.loc["11b", "fold_sm_prototype_8"])

    chem_splits = get_chemsys_ood_splits(df)
    assert len(chem_splits) == 5
    for fname, tr_idx, te_idx in chem_splits:
        tr_c = set(df.iloc[tr_idx]["chemsys"])
        te_c = set(df.iloc[te_idx]["chemsys"])
        assert len(tr_c & te_c) == 0, f"Chemsys leakage in {fname}"


def test_rust_bvse_percolation_monotonicity_and_zero_shot_physics() -> None:
    rust_bin = find_rust_bvse_bin()
    assert rust_bin is not None and rust_bin.exists(), "Compiled Rust BVSE binary missing"
    phys = pd.read_parquet(PROC_DIR / "obelix_physics_features.parquet")
    meta = pd.read_csv(PROC_DIR / "obelix_cif_321.csv")
    assert len(phys) == 321
    assert int(phys.isna().sum().sum()) == 0

    assert np.all(phys["bvse_ea_1d_ev"] >= -1e-9)
    assert np.all(phys["bvse_ea_1d_ev"] <= phys["bvse_ea_2d_ev"] + 1e-9)
    assert np.all(phys["bvse_ea_2d_ev"] <= phys["bvse_ea_3d_ev"] + 1e-9)

    assert np.all(phys["bottleneck_r_3d_a"] <= phys["bottleneck_r_2d_a"] + 1e-9)
    assert np.all(phys["bottleneck_r_2d_a"] <= phys["bottleneck_r_1d_a"] + 1e-9)
    assert np.all(phys["bottleneck_r_1d_a"] <= phys["cavity_r_max_a"] + 1e-9)

    m = meta.merge(phys, on="id")
    rho_bvse_sigma = float(spearmanr(m["bvse_ea_3d_ev"], m["log10_sigma_std"]).statistic)
    assert rho_bvse_sigma < -0.35

    ea_sub = m[m["ea_exp_ev"].notna()]
    rho_bvse_ea = float(spearmanr(ea_sub["bvse_ea_3d_ev"], ea_sub["ea_exp_ev"]).statistic)
    assert rho_bvse_ea > 0.45


def test_rust_bvse_on_disordered_halide_and_bvlain_parity() -> None:
    s_de5 = Structure.from_file(BASE_DIR / "data/raw/obelix/cifs/all_randomized_cifs/de5.cif")
    assert not s_de5.is_ordered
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
        assert float(np.min(dmat)) >= 1.05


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
    assert s_lic["li_metal_compatible"] == 0


def test_laskowski_ea_join_conflict_free() -> None:
    meta = pd.read_csv(PROC_DIR / "obelix_cif_321.csv").set_index("id")
    audit = json.loads((PROC_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    ea_audit = audit["ea_join_audit_cif321"]
    assert ea_audit["matched_total"] == 167
    assert ea_audit["excluded_provenance_conflict"] == 36
    assert ea_audit["ambiguous_multi_energy_merges"] == 0
    assert ea_audit["sg_conflicts_in_matched"] == 0
    assert ea_audit["icsd_conflicts_in_matched"] == 0
    assert ea_audit["sigma_conflicts_in_matched"] == 0
    assert int(meta["ea_exp_ev"].notna().sum()) == 167

    sources = set(meta["ea_source"].dropna().unique())
    assert "laskowski_id_chemsys" not in sources
    assert "laskowski_icsd" not in sources

    # Clean records retained
    assert abs(float(meta.loc["uox", "ea_exp_ev"]) - 0.91) < 1e-6
    assert abs(float(meta.loc["tbu", "ea_exp_ev"]) - 1.02) < 1e-6
    assert abs(float(meta.loc["ro9", "ea_exp_ev"]) - 0.62) < 1e-6
    assert abs(float(meta.loc["mdp", "ea_exp_ev"]) - 0.124) < 1e-6
    # Conflicting polymorph/ICSD/conductivity records rejected
    for conflict_id in ["fft", "5z0", "0o6", "nhq", "qa9", "240", "5bz"]:
        assert pd.isna(meta.loc[conflict_id, "ea_exp_ev"]), f"Expected {conflict_id} to be excluded"
        assert meta.loc[conflict_id, "ea_source"] == "excluded_provenance_conflict"

    pb = pd.read_csv(RESULTS_DIR / "paired_bootstrap_tests.csv")
    assert {"p_mae_two_sided", "p_spearman_two_sided", "p_mae_grouped_two_sided"}.issubset(set(pb.columns))
    row_cs = pb[(pb["regime"] == "Chemsys_OOD_Unc285") & (pb["vs_baseline"] == "Ablation_Physics_Only")].iloc[0]
    assert int(row_cs["n_chemsys_groups"]) == 135
    assert abs(float(row_cs["p_mae_two_sided"]) - 0.0304) < 1e-4
    assert abs(float(row_cs["p_mae_grouped_two_sided"]) - 0.0744) < 1e-4


def test_benchmark_and_candidate_results_integrity() -> None:
    required_files = [
        RESULTS_DIR / "benchmark_prototype_ood_uncensored.csv",
        RESULTS_DIR / "benchmark_prototype_ood_full321.csv",
        RESULTS_DIR / "benchmark_chemsys_ood_uncensored.csv",
        RESULTS_DIR / "benchmark_ea_prototype_ood.csv",
        RESULTS_DIR / "benchmark_structure_matcher_ood_uncensored.csv",
        RESULTS_DIR / "benchmark_structure_matcher_ood_ea.csv",
        RESULTS_DIR / "paired_bootstrap_tests.csv",
        RESULTS_DIR / "paired_bootstrap_structure_matcher.csv",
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

    readme = BASE_DIR / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        forbidden_prefix = "/" + "Users" + "/"
        assert forbidden_prefix not in text, "PII absolute home path found in README.md"
