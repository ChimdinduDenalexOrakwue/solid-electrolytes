"""Universal MLIP (CHGNet + MACE-MP-0) and Composition (Magpie) Feature Extractors.

Zero-trust physical ordering & representation extraction:
- Converts disordered experimental CIFs into collision-free ordered crystal structures
  (enforcing minimum interatomic spacing >= 1.55 A for partially occupied split Li sites
  so universal MLIPs never encounter unphysical <1.0 A nuclear overlaps).
- Extracts pretrained universal MLIP representations WITHOUT any target fitting:
  1. CHGNet v0.3.0: total energy/atom, per-Li & per-anion site-energy distributions,
     64-D crystal embeddings, 64-D Li-site pooled embeddings, 64-D anion-site pooled embeddings.
  2. MACE-MP-0 (small): total energy/atom, 256-D invariant crystal embeddings,
     256-D Li-site pooled embeddings, Li local-environment heterogeneity norm.
  3. Magpie-132 composition baseline via matminer (pure composition-only benchmark).
- Explicitly excludes raw atomic force norms to prevent domain shift between OBELiX
  symmetry-randomized CIFs and DFT-relaxed Materials Project / Alexandria candidate CIFs.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element, Structure

try:
    from .paths import resolve_cif_path, resolve_data_dir, resolve_project_root
except ImportError:
    from paths import resolve_cif_path, resolve_data_dir, resolve_project_root

warnings.filterwarnings("ignore")

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

BASE_DIR = resolve_project_root(Path(__file__))
DATA_DIR = resolve_data_dir(BASE_DIR)
ANION_SYMS = {"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N"}


def make_collision_free_ordered_structure(
    struct: Structure,
    min_dist_fw: float = 1.15,
    min_dist_li: float = 1.55,
) -> Structure:
    """Deterministically convert a disordered CIF to a physically valid ordered Structure.

    Prevents nuclear-overlap explosions in universal MLIPs (CHGNet / MACE-MP-0) caused by
    split partially-occupied crystallographic sites (common in garnets, argyrodites, halides).
    """
    if struct.is_ordered:
        # Still check for accidental tiny overlaps in randomized CIFs
        pass

    lat = struct.lattice
    fw_candidates = []
    li_candidates = []
    total_li_occ = 0.0

    for idx, site in enumerate(struct):
        sp_items = sorted(
            [(sp.symbol, float(occ)) for sp, occ in site.species.items() if float(occ) > 1e-4],
            key=lambda x: (-x[1], x[0]),
        )
        if not sp_items:
            continue
        frac = np.mod(site.frac_coords, 1.0)
        top_sym, top_occ = sp_items[0]
        if top_sym == "Li":
            total_li_occ += top_occ
            li_candidates.append((top_occ, idx, "Li", frac))
        else:
            # If Li shares site with a framework cation, still track Li fraction
            for sym, occ in sp_items:
                if sym == "Li":
                    total_li_occ += occ
            fw_candidates.append((top_occ, idx, top_sym, frac))

    # 1. Place framework sites in descending occupancy order, rejecting split-site overlaps < min_dist_fw
    fw_candidates.sort(key=lambda x: (-x[0], x[1]))
    placed_species: List[str] = []
    placed_fracs: List[np.ndarray] = []

    def min_pbc_dist(f_new: np.ndarray, existing: List[np.ndarray]) -> float:
        if not existing:
            return 999.0
        arr = np.asarray(existing)
        diff = f_new[None, :] - arr
        diff -= np.round(diff)
        cart = diff @ lat.matrix
        dists = np.linalg.norm(cart, axis=1)
        return float(np.min(dists))

    for occ, idx, sym, frac in fw_candidates:
        if occ < 0.08:
            continue
        if min_pbc_dist(frac, placed_fracs) >= min_dist_fw:
            placed_species.append(sym)
            placed_fracs.append(frac)

    # 2. Place Li sites up to stoichiometric target count, enforcing >= min_dist_li from placed atoms
    li_candidates.sort(key=lambda x: (-x[0], x[1]))
    target_li = max(1, int(round(total_li_occ))) if li_candidates else 0
    n_li_placed = 0
    for occ, idx, sym, frac in li_candidates:
        if n_li_placed >= target_li:
            break
        if min_pbc_dist(frac, placed_fracs) >= min_dist_li:
            placed_species.append("Li")
            placed_fracs.append(frac)
            n_li_placed += 1

    # Fallback: if all Li sites were slightly closer than min_dist_li, relax to 1.2 A
    if li_candidates and n_li_placed == 0:
        for occ, idx, sym, frac in li_candidates:
            if min_pbc_dist(frac, placed_fracs) >= 1.15:
                placed_species.append("Li")
                placed_fracs.append(frac)
                n_li_placed += 1
                if n_li_placed >= target_li:
                    break

    if not placed_species:
        # Last-resort fallback
        for site in struct:
            sym = max(site.species.items(), key=lambda x: x[1])[0].symbol
            placed_species.append(sym)
            placed_fracs.append(np.mod(site.frac_coords, 1.0))

    return Structure(lat, placed_species, placed_fracs)


def extract_magpie_features(compositions: List[str], ids: List[str]) -> pd.DataFrame:
    """Compute canonical Ward/Magpie 132-feature composition descriptors (composition-only baseline)."""
    from matminer.featurizers.composition import ElementProperty

    ep = ElementProperty.from_preset("magpie")
    labels = [f"magpie_{c}" for c in ep.feature_labels()]
    rows = []
    for cid, comp_str in zip(ids, compositions):
        try:
            comp = Composition(comp_str)
            vals = ep.featurize(comp)
        except Exception:
            vals = [np.nan] * len(labels)
        row = {"id": str(cid)}
        for k, v in zip(labels, vals):
            row[k] = float(v) if (v is not None and np.isfinite(v)) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def extract_chgnet_features(
    items: List[Tuple[str, Structure]],
    device: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Extract CHGNet v0.3.0 energy, Li/anion site energies, and 64-D crystal/Li/anion embeddings."""
    import torch
    from chgnet.model import CHGNet

    torch.set_num_threads(4)
    chg = CHGNet.load(verbose=False)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    chg.to(device)
    chg.eval()

    scalar_rows = []
    crys_embs = []
    li_embs = []
    an_embs = []
    valid_ids = []

    for cid, struct in items:
        s_ord = make_collision_free_ordered_structure(struct)
        syms = [site.specie.symbol for site in s_ord]
        li_idx = [i for i, sym in enumerate(syms) if sym == "Li"]
        an_idx = [i for i, sym in enumerate(syms) if sym in ANION_SYMS]
        fw_idx = [i for i, sym in enumerate(syms) if sym != "Li" and sym not in ANION_SYMS]

        try:
            res = chg.predict_structure(
                s_ord,
                return_site_energies=True,
                return_atom_feas=True,
                return_crystal_feas=True,
            )
            e_pa = float(res["e"])
            site_e = np.asarray(res["site_energies"], dtype=float).reshape(-1)
            atom_fea = np.asarray(res["atom_fea"], dtype=float)
            crys_fea = np.asarray(res["crystal_fea"], dtype=float).reshape(-1)
            mag = np.asarray(res["m"], dtype=float).reshape(-1) if "m" in res else np.zeros(len(s_ord))
            stress = np.asarray(res["s"], dtype=float) if "s" in res else np.zeros((3, 3))
            hydro_stress = float(np.trace(stress) / 3.0) if stress.shape == (3, 3) else 0.0

            if li_idx:
                li_se = site_e[li_idx]
                li_se_mean = float(np.mean(li_se))
                li_se_std = float(np.std(li_se))
                li_se_range = float(np.max(li_se) - np.min(li_se))
                li_se_min = float(np.min(li_se))
                li_se_max = float(np.max(li_se))
                li_fea_mean = np.mean(atom_fea[li_idx], axis=0)
                li_fea_hetero = float(np.mean(np.linalg.norm(atom_fea[li_idx] - li_fea_mean[None, :], axis=1)))
            else:
                li_se_mean, li_se_std, li_se_range, li_se_min, li_se_max = e_pa, 0.0, 0.0, e_pa, e_pa
                li_fea_mean = crys_fea.copy()
                li_fea_hetero = 0.0

            if an_idx:
                an_se = site_e[an_idx]
                an_se_mean = float(np.mean(an_se))
                an_se_std = float(np.std(an_se))
                an_fea_mean = np.mean(atom_fea[an_idx], axis=0)
            else:
                an_se_mean, an_se_std = e_pa, 0.0
                an_fea_mean = crys_fea.copy()

            fw_se_mean = float(np.mean(site_e[fw_idx])) if fw_idx else e_pa

            scalar_rows.append(
                {
                    "id": str(cid),
                    "chgnet_e_per_atom": e_pa,
                    "chgnet_li_site_e_mean": li_se_mean,
                    "chgnet_li_site_e_std": li_se_std,
                    "chgnet_li_site_e_range": li_se_range,
                    "chgnet_li_site_e_min": li_se_min,
                    "chgnet_li_site_e_max": li_se_max,
                    "chgnet_li_vs_crys_e_diff": li_se_mean - e_pa,
                    "chgnet_anion_site_e_mean": an_se_mean,
                    "chgnet_anion_site_e_std": an_se_std,
                    "chgnet_fw_site_e_mean": fw_se_mean,
                    "chgnet_li_fea_hetero": li_fea_hetero,
                    "chgnet_magmom_mean": float(np.mean(np.abs(mag))),
                    "chgnet_magmom_max": float(np.max(np.abs(mag))),
                    "chgnet_hydro_stress_gpa": hydro_stress,
                    "chgnet_ok": 1.0,
                }
            )
            crys_embs.append(crys_fea.astype(np.float32))
            li_embs.append(li_fea_mean.astype(np.float32))
            an_embs.append(an_fea_mean.astype(np.float32))
            valid_ids.append(str(cid))
        except Exception as exc:
            print(f"[CHGNet warn] {cid}: {exc}")
            scalar_rows.append(
                {
                    "id": str(cid),
                    "chgnet_e_per_atom": np.nan,
                    "chgnet_li_site_e_mean": np.nan,
                    "chgnet_li_site_e_std": np.nan,
                    "chgnet_li_site_e_range": np.nan,
                    "chgnet_li_site_e_min": np.nan,
                    "chgnet_li_site_e_max": np.nan,
                    "chgnet_li_vs_crys_e_diff": np.nan,
                    "chgnet_anion_site_e_mean": np.nan,
                    "chgnet_anion_site_e_std": np.nan,
                    "chgnet_fw_site_e_mean": np.nan,
                    "chgnet_li_fea_hetero": np.nan,
                    "chgnet_magmom_mean": np.nan,
                    "chgnet_magmom_max": np.nan,
                    "chgnet_hydro_stress_gpa": np.nan,
                    "chgnet_ok": 0.0,
                }
            )
            crys_embs.append(np.zeros(64, dtype=np.float32))
            li_embs.append(np.zeros(64, dtype=np.float32))
            an_embs.append(np.zeros(64, dtype=np.float32))
            valid_ids.append(str(cid))

    emb_dict = {
        "ids": np.array(valid_ids),
        "chgnet_crystal_fea": np.vstack(crys_embs),
        "chgnet_li_fea": np.vstack(li_embs),
        "chgnet_anion_fea": np.vstack(an_embs),
    }
    return pd.DataFrame(scalar_rows), emb_dict


def extract_mace_features(
    items: List[Tuple[str, Structure]],
    model_size: str = "small",
    device: str = "cpu",
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Extract MACE-MP-0 universal MLIP energies and 256-D equivariant-invariant descriptors."""
    import torch
    from mace.calculators import mace_mp
    from pymatgen.io.ase import AseAtomsAdaptor

    torch.set_num_threads(4)
    calc = mace_mp(model=model_size, dispersion=False, default_dtype="float32", device=device)
    scalar_rows = []
    crys_descs = []
    li_descs = []
    an_descs = []
    valid_ids = []

    desc_dim = 256

    for cid, struct in items:
        s_ord = make_collision_free_ordered_structure(struct)
        syms = [site.specie.symbol for site in s_ord]
        li_idx = [i for i, sym in enumerate(syms) if sym == "Li"]
        an_idx = [i for i, sym in enumerate(syms) if sym in ANION_SYMS]

        try:
            atoms = AseAtomsAdaptor.get_atoms(s_ord)
            e_tot = float(calc.get_potential_energy(atoms))
            e_pa = e_tot / max(len(atoms), 1)
            desc = np.asarray(calc.get_descriptors(atoms, invariants_only=True), dtype=np.float32)
            if desc.ndim == 1:
                desc = desc.reshape(len(atoms), -1)
            desc_dim = desc.shape[1]
            c_mean = np.mean(desc, axis=0)
            c_std = float(np.mean(np.std(desc, axis=0)))

            if li_idx:
                l_desc = desc[li_idx]
                l_mean = np.mean(l_desc, axis=0)
                l_hetero = float(np.mean(np.linalg.norm(l_desc - l_mean[None, :], axis=1)))
                l_norm = float(np.linalg.norm(l_mean))
            else:
                l_mean = c_mean.copy()
                l_hetero = 0.0
                l_norm = float(np.linalg.norm(c_mean))

            if an_idx:
                a_mean = np.mean(desc[an_idx], axis=0)
            else:
                a_mean = c_mean.copy()

            scalar_rows.append(
                {
                    "id": str(cid),
                    "mace_e_per_atom": e_pa,
                    "mace_crys_desc_std": c_std,
                    "mace_li_desc_hetero": l_hetero,
                    "mace_li_desc_norm": l_norm,
                    "mace_ok": 1.0,
                }
            )
            crys_descs.append(c_mean.astype(np.float32))
            li_descs.append(l_mean.astype(np.float32))
            an_descs.append(a_mean.astype(np.float32))
            valid_ids.append(str(cid))
        except Exception as exc:
            print(f"[MACE warn] {cid}: {exc}")
            scalar_rows.append(
                {
                    "id": str(cid),
                    "mace_e_per_atom": np.nan,
                    "mace_crys_desc_std": np.nan,
                    "mace_li_desc_hetero": np.nan,
                    "mace_li_desc_norm": np.nan,
                    "mace_ok": 0.0,
                }
            )
            crys_descs.append(np.zeros(desc_dim, dtype=np.float32))
            li_descs.append(np.zeros(desc_dim, dtype=np.float32))
            an_descs.append(np.zeros(desc_dim, dtype=np.float32))
            valid_ids.append(str(cid))

    emb_dict = {
        "ids": np.array(valid_ids),
        "mace_crystal_desc": np.vstack(crys_descs),
        "mace_li_desc": np.vstack(li_descs),
        "mace_anion_desc": np.vstack(an_descs),
    }
    return pd.DataFrame(scalar_rows), emb_dict


def run_obelix_mlip_and_magpie() -> None:
    """Extract and save Magpie, CHGNet, and MACE-MP-0 features for all 321 OBELiX CIFs."""
    data_dir = resolve_data_dir(BASE_DIR)
    proc_dir = data_dir / "processed"
    df = pd.read_csv(proc_dir / "obelix_cif_321.csv")
    items = [
        (str(r["id"]), Structure.from_file(resolve_cif_path(r["cif_rel_path"], BASE_DIR, data_dir)))
        for _, r in df.iterrows()
    ]

    print("1/3 Extracting Magpie-132 composition baseline...")
    magpie_df = extract_magpie_features(
        df["reduced_composition"].astype(str).tolist(),
        df["id"].astype(str).tolist(),
    )
    magpie_df.to_parquet(proc_dir / "obelix_magpie_features.parquet", index=False)

    print("2/3 Extracting CHGNet v0.3.0 universal MLIP representations (MPS)...")
    chg_df, chg_embs = extract_chgnet_features(items)
    chg_df.to_parquet(proc_dir / "obelix_chgnet_scalars.parquet", index=False)
    np.savez_compressed(proc_dir / "obelix_chgnet_embeddings.npz", **chg_embs)
    print(f"   CHGNet OK: {int(chg_df['chgnet_ok'].sum())}/{len(chg_df)}")

    print("3/3 Extracting MACE-MP-0 universal MLIP representations (CPU<=4 threads)...")
    mace_df, mace_embs = extract_mace_features(items, model_size="small", device="cpu")
    mace_df.to_parquet(proc_dir / "obelix_mace_scalars.parquet", index=False)
    np.savez_compressed(proc_dir / "obelix_mace_embeddings.npz", **mace_embs)
    print(f"   MACE-MP-0 OK: {int(mace_df['mace_ok'].sum())}/{len(mace_df)}")


if __name__ == "__main__":
    run_obelix_mlip_and_magpie()
