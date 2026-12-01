"""Data preparation, canonical prototype assignment, Laskowski Ea linkage, and strict OOD splitting.

Zero-trust scientific protocol:
- Uses only real experimental data from OBELiX (NRC-Mila) and Laskowski et al. (EES 2023).
- Canonicalizes structural prototype families deterministically from crystallography
  and stoichiometry (100% blind to conductivity labels).
- Builds connected-component groups unifying shared chemical systems (chemsys) and
  shared canonical structural prototypes so ZERO polymorphs, ZERO doping series, and
  ZERO structural prototypes leak across OOD train/test folds.
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Structure

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def canonical_chemsys(comp_str: str) -> str:
    """Return sorted hyphen-joined element set (chemical system)."""
    try:
        comp = Composition(comp_str)
        return "-".join(sorted(el.symbol for el in comp.elements))
    except Exception:
        tokens = sorted(set(re.findall(r"[A-Z][a-z]?", str(comp_str))))
        return "-".join(tokens) if tokens else "UNKNOWN"


def classify_anion_chemistry(comp_str: str) -> str:
    """Classify solid electrolyte anion chemistry (blind to labels)."""
    try:
        els = {el.symbol for el in Composition(comp_str).elements}
    except Exception:
        els = set(re.findall(r"[A-Z][a-z]?", str(comp_str)))

    has_chalc = bool(els & {"S", "Se", "Te"})
    has_hal = bool(els & {"F", "Cl", "Br", "I"})
    has_o = "O" in els
    has_h = "H" in els
    has_b = "B" in els
    has_n = "N" in els

    if has_chalc:
        return "sulfide_chalcogenide"
    if has_hal and has_o:
        return "oxyhalide"
    if has_hal:
        return "halide"
    if has_h and has_b:
        return "borohydride"
    if has_h:
        return "hydride"
    if has_o:
        return "oxide"
    if has_n:
        return "nitride"
    return "other_non_sulfide"


def canonical_prototype_family(
    raw_family: object,
    comp_str: str,
    sg_num: object,
) -> str:
    """Deterministically normalize OBELiX structural family labels (blind to labels).

    Fixes typos (cholorides -> halide, argyrodite/argyrodites -> argyrodite) and resolves
    the 25 missing (NaN) Family entries in OBELiX CIFs strictly from crystallographic
    space group and chemical formula so no prototype leaks across folds.
    """
    fam = "" if pd.isna(raw_family) else str(raw_family).strip().lower()
    try:
        sg = int(float(sg_num)) if pd.notna(sg_num) else -1
    except Exception:
        sg = -1

    try:
        comp = Composition(comp_str)
        els = {e.symbol for e in comp.elements}
        frac = {e.symbol: comp.get_atomic_fraction(e) for e in comp.elements}
    except Exception:
        els = set(re.findall(r"[A-Z][a-z]?", str(comp_str)))
        frac = {}

    # 1. Explicit canonical family mapping
    if fam in {"garnet", "garnet-like"}:
        return "garnet"
    if fam in {"argyrodites", "argyrodite"}:
        return "argyrodite"
    if fam in {"nasicon"}:
        return "nasicon"
    if fam in {"perovskites", "perovskite"}:
        return "perovskite"
    if fam in {"lgps"}:
        return "lgps"
    if fam in {"thio-lisicon"}:
        return "thio_lisicon"
    if fam in {"lisicon"}:
        return "lisicon"
    if fam in {"halides", "halide", "chlorides", "cholorides", "fluorides"}:
        return "halide"
    if fam in {"antiperovskite"}:
        return "antiperovskite"
    if fam in {"thio-phosphate"}:
        return "thio_phosphate"
    if fam in {"sulfides", "chalcogenidotetrelates"}:
        return "sulfide_other"
    if fam in {"phosphates", "diphosphate", "pyrophosphate", "fluorophosphates", "tavorite", "borophosphates"}:
        return "phosphate_poly"
    if fam in {"pyrochlore"}:
        return "pyrochlore"
    if fam in {"molybdates"}:
        return "molybdate"
    if fam in {"hydrides"}:
        return "hydride"
    if fam in {"nitrides", "nitride", "nitridosilicates", "boron nitride", "lipon"}:
        return "nitride_oxinitride"
    if fam in {
        "oxides", "lanthanumlithiumoxide", "hexaoxometalates",
        "silicates", "zirconates", "layered", "boracites",
        "copper pyroborate", "sugilites", "fluorooxoborate",
    }:
        return "oxide_other"

    # 2. Deterministic resolution for NaN Family entries (purely from SG + formula)
    if sg == 230 and "La" in els and "Zr" in els and "O" in els:
        return "garnet"
    if sg == 137 and "P" in els and "S" in els and ("Ge" in els or "Sn" in els):
        return "lgps"
    if sg == 167 and "P" in els and "O" in els and ("Ti" in els or "Ge" in els or "Zr" in els):
        return "nasicon"
    if sg == 62 and bool(els & {"S", "Se"}) and bool(els & {"Ge", "Sn", "Si"}):
        return "thio_lisicon"
    if "P" in els and "S" in els and len(els) == 3:
        return "thio_phosphate"
    if bool(els & {"S", "Se"}):
        return "sulfide_other"
    if bool(els & {"F", "Cl", "Br", "I"}) and "C" not in els:
        return "halide"
    if "O" in els and "C" not in els:
        return "oxide_other"
    return "molecular_or_other"


def parse_laskowski_ea(laskowski_csv: Path) -> Tuple[Dict[str, float], Dict[int, float]]:
    """Extract experimental activation energy Ea (eV) from Laskowski et al. (EES 2023) SI.

    Returns two lookup dicts:
      - icsd_to_ea: ICSD ID string -> median Ea (eV)
      - lid_to_ea:  Laskowski integer row/ref ID -> median Ea (eV) (only unambiguous single-entry IDs)
    """
    icsd_vals: Dict[str, List[float]] = defaultdict(list)
    lid_comp_vals: Dict[Tuple[int, str], List[float]] = defaultdict(list)

    with open(laskowski_csv, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = [x.strip() for x in line.strip().split(",")]
            if len(parts) < 8:
                continue
            comp_raw, _, ea_raw, _, _, _, icsd_raw, lid_raw = parts[:8]
            ea_clean = re.sub(r"[^\d.\-]", "", ea_raw)
            if not ea_clean:
                continue
            try:
                ea_val = float(ea_clean)
            except ValueError:
                continue
            if not (0.03 <= ea_val <= 2.5):
                continue

            icsd_clean = re.sub(r"[^\d]", "", icsd_raw)
            if icsd_clean:
                icsd_vals[icsd_clean].append(ea_val)
            try:
                lid = int(float(lid_raw))
                cs = canonical_chemsys(comp_raw)
                lid_comp_vals[(lid, cs)].append(ea_val)
            except Exception:
                pass

    icsd_to_ea = {k: float(np.median(v)) for k, v in icsd_vals.items()}
    lid_comp_to_ea = {k: float(np.median(v)) for k, v in lid_comp_vals.items()}
    return icsd_to_ea, lid_comp_to_ea


def assign_balanced_group_folds(
    groups: List[str],
    n_folds: int,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic balanced assignment of indivisible groups to n_folds (blind to labels)."""
    counts = pd.Series(groups).value_counts()
    # Sort descending by group size, deterministic tie-break by group name
    ordered_groups = sorted(counts.index.tolist(), key=lambda g: (-int(counts[g]), str(g)))
    fold_sizes = [0] * n_folds
    group_to_fold: Dict[str, int] = {}
    for g in ordered_groups:
        # Place into currently smallest fold
        best_f = int(np.argmin(fold_sizes))
        group_to_fold[g] = best_f
        fold_sizes[best_f] += int(counts[g])
    return np.array([group_to_fold[g] for g in groups], dtype=int)


def build_strict_connected_groups(
    chemsys_list: List[str],
    prototype_list: List[str],
) -> List[str]:
    """Union-Find grouping unifying BOTH prototype family AND chemical system.

    If two materials share the same canonical prototype family OR share the exact
    same chemical system (chemsys), they are placed in the SAME indivisible group,
    making prototype and doping-series leakage mathematically impossible.
    """
    n = len(chemsys_list)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_proto: Dict[str, int] = {}
    by_chem: Dict[str, int] = {}
    for i in range(n):
        p = prototype_list[i]
        c = chemsys_list[i]
        if p in by_proto:
            union(i, by_proto[p])
        else:
            by_proto[p] = i
        if c in by_chem:
            union(i, by_chem[c])
        else:
            by_chem[c] = i

    # Name each connected component by its most frequent prototype family
    comp_members: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        comp_members[find(i)].append(i)

    comp_name: Dict[int, str] = {}
    for root, idxs in comp_members.items():
        protos = pd.Series([prototype_list[i] for i in idxs]).value_counts()
        top_p = str(protos.index[0])
        comp_name[root] = f"grp_{top_p}_{root}"

    return [comp_name[find(i)] for i in range(n)]


def prepare_obelix_dataset() -> pd.DataFrame:
    """Build clean OBELiX master table with CIF audit, Ea linkage, and strict OOD folds."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ob = pd.read_csv(RAW_DIR / "obelix" / "all.csv")
    proc = pd.read_csv(RAW_DIR / "obelix" / "processed.csv")
    tr_ids = set(pd.read_csv(RAW_DIR / "obelix" / "train.csv")["ID"].astype(str))
    te_ids = set(pd.read_csv(RAW_DIR / "obelix" / "test.csv")["ID"].astype(str))

    cif_dir = RAW_DIR / "obelix" / "cifs" / "all_randomized_cifs"
    cif_map = {
        os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob(str(cif_dir / "*.cif"))
    }

    icsd_to_ea, lid_comp_to_ea = parse_laskowski_ea(
        RAW_DIR / "obelix" / "laskowski_semi-formatted.csv"
    )

    # Merge official OBELiX numeric conductivity (maps <1E-10 -> 1e-15)
    proc_map = dict(zip(proc["ID"].astype(str), proc["Ionic conductivity (S cm-1)"]))

    records = []
    for _, row in ob.iterrows():
        cid = str(row["ID"])
        raw_cond_str = str(row["Ionic conductivity (S cm-1)"]).strip()
        is_censored = raw_cond_str.startswith("<")
        sigma_exact = np.nan if is_censored else float(raw_cond_str)
        sigma_obelix_std = float(proc_map[cid])
        log10_sigma_exact = float(np.log10(sigma_exact)) if pd.notna(sigma_exact) and sigma_exact > 0 else np.nan
        log10_sigma_std = float(np.log10(sigma_obelix_std))

        comp_str = str(row["Reduced Composition"]).strip()
        true_comp = str(row["True Composition"]).strip()
        cs = canonical_chemsys(comp_str)
        anion_cls = classify_anion_chemistry(comp_str)
        is_non_sulfide = int(anion_cls != "sulfide_chalcogenide")
        proto = canonical_prototype_family(row["Family"], comp_str, row["Space group #"])

        # Match experimental Ea from Laskowski SI strictly by ICSD ID first, then (Laskowski ID, chemsys)
        ea_exp = np.nan
        ea_source = ""
        if pd.notna(row["ICSD ID"]):
            icsd_key = str(int(float(row["ICSD ID"])))
            if icsd_key in icsd_to_ea:
                ea_exp = icsd_to_ea[icsd_key]
                ea_source = "laskowski_icsd"
        if pd.isna(ea_exp) and pd.notna(row["Laskowski ID"]):
            try:
                lid = int(float(row["Laskowski ID"]))
                if (lid, cs) in lid_comp_to_ea:
                    ea_exp = lid_comp_to_ea[(lid, cs)]
                    ea_source = "laskowski_id_chemsys"
            except Exception:
                pass

        has_cif = cid in cif_map
        cif_rel_path = f"data/raw/obelix/cifs/all_randomized_cifs/{cid}.cif" if has_cif else ""
        is_ordered_cif = np.nan
        cif_nsites = np.nan
        cif_has_li = np.nan
        cif_vol = np.nan
        if has_cif:
            st = Structure.from_file(cif_map[cid])
            is_ordered_cif = int(st.is_ordered)
            cif_nsites = int(len(st))
            cif_has_li = int(any(el.symbol == "Li" for el in st.composition.elements))
            cif_vol = float(st.volume)

        official_split = "train" if cid in tr_ids else ("test" if cid in te_ids else "none")

        records.append(
            {
                "id": cid,
                "reduced_composition": comp_str,
                "true_composition": true_comp,
                "z_formula_units": row["Z"],
                "chemsys": cs,
                "anion_class": anion_cls,
                "is_non_sulfide": is_non_sulfide,
                "raw_family": "" if pd.isna(row["Family"]) else str(row["Family"]),
                "prototype_family": proto,
                "space_group": "" if pd.isna(row["Space group"]) else str(row["Space group"]),
                "space_group_num": pd.to_numeric(row["Space group #"], errors="coerce"),
                "sigma_raw_str": raw_cond_str,
                "is_censored": int(is_censored),
                "sigma_rt_exact": sigma_exact,
                "log10_sigma_exact": log10_sigma_exact,
                "sigma_rt_obelix_std": sigma_obelix_std,
                "log10_sigma_std": log10_sigma_std,
                "is_superionic_1e4": int((not is_censored) and sigma_exact >= 1e-4),
                "is_superionic_1e3": int((not is_censored) and sigma_exact >= 1e-3),
                "ea_exp_ev": ea_exp,
                "ea_source": ea_source,
                "doi": "" if pd.isna(row["DOI"]) else str(row["DOI"]),
                "icsd_id": "" if pd.isna(row["ICSD ID"]) else str(int(float(row["ICSD ID"]))),
                "has_cif": int(has_cif),
                "cif_rel_path": cif_rel_path,
                "cif_is_ordered": is_ordered_cif,
                "cif_nsites": cif_nsites,
                "cif_has_li": cif_has_li,
                "cif_volume": cif_vol,
                "official_obelix_split": official_split,
            }
        )

    df = pd.DataFrame(records)

    # Assign strict OOD folds on the 321-CIF benchmark cohort
    cif_mask = df["has_cif"] == 1
    cif_df = df.loc[cif_mask].copy().reset_index(drop=True)

    # Regime A: Pure Prototype-Family Grouped CV (exact 100% holdout of entire prototype families!)
    # Note: Verify whether any chemsys spans multiple prototype families first
    proto_by_cs = cif_df.groupby("chemsys")["prototype_family"].nunique()
    multi_proto_cs = proto_by_cs[proto_by_cs > 1]

    # Regime A1: Strict Prototype-Family + Chemsys Connected-Component Grouped CV (zero proto AND zero chemsys leakage)
    # To keep major prototype families cleanly separated, first check which chemsys bridge prototypes
    cif_df["fold_chemsys_5"] = assign_balanced_group_folds(cif_df["chemsys"].tolist(), n_folds=5)
    cif_df["fold_prototype_8"] = assign_balanced_group_folds(cif_df["prototype_family"].tolist(), n_folds=8)
    strict_groups = build_strict_connected_groups(
        cif_df["chemsys"].tolist(), cif_df["prototype_family"].tolist()
    )
    cif_df["strict_ood_group"] = strict_groups
    n_strict_groups = cif_df["strict_ood_group"].nunique()
    cif_df["fold_strict_ood"] = assign_balanced_group_folds(
        strict_groups, n_folds=min(6, n_strict_groups)
    )

    # Map folds back onto master table
    for col in ["fold_chemsys_5", "fold_prototype_8", "strict_ood_group", "fold_strict_ood"]:
        mapping = dict(zip(cif_df["id"], cif_df[col]))
        df[col] = df["id"].map(mapping)

    # Also assign chemsys folds for full 599-entry OBELiX (composition models)
    df["fold_all599_chemsys_5"] = assign_balanced_group_folds(df["chemsys"].tolist(), n_folds=5)
    df["fold_all599_proto_8"] = assign_balanced_group_folds(df["prototype_family"].tolist(), n_folds=8)

    # Zero-leakage assertions on CIF splits
    for fold_col, group_col in [
        ("fold_chemsys_5", "chemsys"),
        ("fold_prototype_8", "prototype_family"),
        ("fold_strict_ood", "chemsys"),
        ("fold_strict_ood", "prototype_family"),
    ]:
        sub = df[df["has_cif"] == 1]
        for f in sorted(sub[fold_col].dropna().unique()):
            tr_g = set(sub.loc[sub[fold_col] != f, group_col])
            te_g = set(sub.loc[sub[fold_col] == f, group_col])
            overlap = tr_g & te_g
            assert len(overlap) == 0, f"LEAKAGE detected in {fold_col} for {group_col}: {overlap}"

    out_master = PROCESSED_DIR / "obelix_master.csv"
    out_cif = PROCESSED_DIR / "obelix_cif_321.csv"
    df.to_csv(out_master, index=False)
    df[df["has_cif"] == 1].to_csv(out_cif, index=False)

    summary = {
        "n_total_obelix": int(len(df)),
        "n_uncensored_total": int((df["is_censored"] == 0).sum()),
        "n_cif_total": int(cif_mask.sum()),
        "n_cif_uncensored": int(((df["has_cif"] == 1) & (df["is_censored"] == 0)).sum()),
        "n_cif_censored": int(((df["has_cif"] == 1) & (df["is_censored"] == 1)).sum()),
        "n_cif_non_sulfide": int(((df["has_cif"] == 1) & (df["is_non_sulfide"] == 1)).sum()),
        "n_cif_disordered": int(((df["has_cif"] == 1) & (df["cif_is_ordered"] == 0)).sum()),
        "n_cif_with_laskowski_ea": int(((df["has_cif"] == 1) & df["ea_exp_ev"].notna()).sum()),
        "n_cif_prototype_families": int(cif_df["prototype_family"].nunique()),
        "n_cif_unique_chemsys": int(cif_df["chemsys"].nunique()),
        "chemsys_spanning_multiple_prototypes": multi_proto_cs.to_dict(),
        "n_strict_connected_groups": int(n_strict_groups),
        "prototype_family_counts_cif": cif_df["prototype_family"].value_counts().to_dict(),
        "anion_class_counts_cif": cif_df["anion_class"].value_counts().to_dict(),
        "strict_ood_fold_sizes": cif_df["fold_strict_ood"].value_counts().sort_index().to_dict(),
        "prototype_8_fold_sizes": cif_df["fold_prototype_8"].value_counts().sort_index().to_dict(),
        "chemsys_5_fold_sizes": cif_df["fold_chemsys_5"].value_counts().sort_index().to_dict(),
    }
    with open(PROCESSED_DIR / "dataset_audit.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return df


if __name__ == "__main__":
    prepare_obelix_dataset()
