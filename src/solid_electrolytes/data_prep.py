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

import csv
import glob
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure

try:
    from .mlip_features import make_collision_free_ordered_structure
    from .paths import resolve_data_dir, resolve_project_root
except ImportError:
    from mlip_features import make_collision_free_ordered_structure
    from paths import resolve_data_dir, resolve_project_root

BASE_DIR = resolve_project_root(Path(__file__))
DATA_DIR = resolve_data_dir(BASE_DIR)
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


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


def _normalize_laskowski_composition(comp_str: object) -> Optional[Composition]:
    """Parse a chemical formula into a pymatgen Composition strictly (no OCR guessing)."""
    s = "" if pd.isna(comp_str) else str(comp_str).strip()
    if not s:
        return None
    # Strip combining overline / PDF formatting characters and leading polymorph prefixes
    s = s.replace("\u0305", "").replace("\u203e", "")
    s = re.sub(r"^[αβγδr]-", "", s)
    s = s.replace(" ", "")
    if "*" in s:
        try:
            total = Composition()
            for part in s.split("*"):
                m = re.match(r"^(\d+(?:\.\d+)?)(.+)$", part)
                if m:
                    total += Composition(m.group(2)) * float(m.group(1))
                else:
                    total += Composition(part)
            return total
        except Exception:
            return None
    try:
        return Composition(s)
    except Exception:
        return None


def _max_stoich_fraction_diff(c1: Optional[Composition], c2: Optional[Composition]) -> float:
    """Maximum absolute atomic-fraction difference between two reduced stoichiometries."""
    if c1 is None or c2 is None:
        return 1.0
    f1 = c1.fractional_composition.get_el_amt_dict()
    f2 = c2.fractional_composition.get_el_amt_dict()
    if set(f1.keys()) != set(f2.keys()):
        return 1.0
    return max(abs(f1[el] - f2[el]) for el in f1)


def _parse_laskowski_lids(lid_raw: str) -> List[int]:
    """Parse single integer or small hyphenated reference range (e.g. '194-195')."""
    s = str(lid_raw).strip()
    if not s:
        return []
    m = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", s)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if 0 <= hi - lo <= 5:
            return list(range(lo, hi + 1))
    nums = re.findall(r"\d+", s)
    return [int(n) for n in nums] if len(nums) <= 3 else []


def _parse_sigma_entry(raw: object) -> Tuple[Optional[float], bool]:
    """Return (numeric sigma S/cm or None, is_censored_lt_1e10)."""
    s = "" if pd.isna(raw) else str(raw).strip()
    s = s.replace("\u0305", "").replace("\u203e", "").replace("\u2212", "-").replace(" ", "")
    if not s:
        return None, False
    if s.startswith("<"):
        return None, True
    s_num = re.sub(r"[^\d.eE+\-]", "", s)
    try:
        val = float(s_num)
        return (val if val > 0 else None), False
    except ValueError:
        return None, False


def _sigma_matches_provenance(ob_sig: object, lk_sig: object, tol_log10: float = 0.05) -> bool:
    """Check whether OBELiX and Laskowski room-temperature conductivities agree."""
    v1, c1 = _parse_sigma_entry(ob_sig)
    v2, c2 = _parse_sigma_entry(lk_sig)
    if c1 and c2:
        return True
    if v1 is not None and v2 is not None:
        return abs(math.log10(v1) - math.log10(v2)) <= tol_log10
    if c2 and v1 is not None and v1 <= 1e-10:
        return True
    if c1 and v2 is not None and v2 <= 1e-10:
        return True
    return False


def parse_laskowski_ea(laskowski_csv: Path) -> List[Dict[str, Any]]:
    """Parse experimental activation energies Ea (eV) from Laskowski et al. (EES 2023) SI.

    Strict zero-averaging provenance parser:
      - Reconstructs wrapped 2/3-line formulas ONLY when a data row has an empty formula
        column and immediately adjacent line(s) contain ONLY formula text.
      - Keeps ONLY rows with a valid activation energy (0.03 <= Ea <= 2.5 eV) and a
        cleanly parsed normalized stoichiometry (rejecting unparseable PDF-OCR artifacts).
      - Returns individual measurement records (never collapsing or averaging distinct
        compositions or distinct activation energies by ICSD ID or chemical system).
    """
    raw_rows: List[Tuple[int, List[str]]] = []
    with open(laskowski_csv, encoding="utf-8", errors="ignore") as f:
        for lineno, parts in enumerate(csv.reader(f), 1):
            cleaned = [x.strip() for x in parts]
            while len(cleaned) < 8:
                cleaned.append("")
            raw_rows.append((lineno, cleaned[:8]))

    def _is_formula_only_line(cols: List[str]) -> bool:
        return bool(cols[0]) and all(c == "" for c in cols[1:])

    records: List[Dict[str, Any]] = []
    for idx, (lineno, cols) in enumerate(raw_rows):
        comp_raw, sig_raw, ea_raw, _sg_sym, sg_num_raw, _extra, icsd_raw, lid_raw = cols
        ea_clean = re.sub(r"[^\d.\-]", "", ea_raw)
        if not ea_clean:
            continue
        try:
            ea_val = float(ea_clean)
        except ValueError:
            continue
        if not (0.03 <= ea_val <= 2.5):
            continue

        comp_text = comp_raw
        if not comp_text:
            pieces: List[str] = []
            if idx > 0 and _is_formula_only_line(raw_rows[idx - 1][1]):
                pieces.append(raw_rows[idx - 1][1][0])
            if idx + 1 < len(raw_rows) and _is_formula_only_line(raw_rows[idx + 1][1]):
                pieces.append(raw_rows[idx + 1][1][0])
            comp_text = "".join(pieces)

        comp_obj = _normalize_laskowski_composition(comp_text)
        if comp_obj is None:
            continue

        icsd_clean = re.sub(r"[^\d]", "", icsd_raw)
        lids = _parse_laskowski_lids(lid_raw)
        sg_num: Optional[int] = None
        sg_digits = re.sub(r"[^\d.]", "", sg_num_raw)
        if sg_digits:
            try:
                sg_num = int(float(sg_digits))
            except ValueError:
                sg_num = None

        records.append(
            {
                "lineno": lineno,
                "comp_raw": comp_text,
                "comp_obj": comp_obj,
                "reduced_formula": comp_obj.reduced_formula,
                "sig_raw": sig_raw,
                "ea_val": ea_val,
                "sg_num": sg_num,
                "icsd": icsd_clean,
                "lids": lids,
            }
        )
    return records


def _has_sigma_provenance(raw: object) -> bool:
    """Return True if a conductivity string provides a numeric value or `<` censor bound."""
    val, censored = _parse_sigma_entry(raw)
    return (val is not None) or censored


def _record_provenance_conflicts(
    sg_ob: Optional[int],
    icsd_key: str,
    sigma_raw: object,
    rec: Dict[str, Any],
    tol_log10: float = 0.05,
) -> List[str]:
    """Return list of explicit provenance conflicts whenever both OBELiX and Laskowski supply a field."""
    conflicts: List[str] = []
    if sg_ob is not None and rec["sg_num"] is not None and int(rec["sg_num"]) != int(sg_ob):
        conflicts.append("space_group")
    if icsd_key and rec["icsd"] and str(rec["icsd"]) != str(icsd_key):
        conflicts.append("icsd")
    if _has_sigma_provenance(sigma_raw) and _has_sigma_provenance(rec["sig_raw"]):
        if not _sigma_matches_provenance(sigma_raw, rec["sig_raw"], tol_log10=tol_log10):
            conflicts.append("sigma_rt")
    return conflicts


def match_laskowski_ea_strict(
    comp_str: str,
    true_comp_str: str,
    laskowski_id: object,
    icsd_id: object,
    sg_num: object,
    sigma_raw: object,
    laskowski_records: List[Dict[str, Any]],
    stoich_tol: float = 1e-3,
    sigma_tol_log10: float = 0.05,
) -> Tuple[float, str, Optional[int]]:
    """Match an OBELiX entry to Laskowski Ea strictly by stoichiometry + conflict-free provenance.

    Rules (zero silent averaging and zero conflicting polymorph/sample provenance merges):
      1. Require matching Laskowski reference ID (`lid`) AND matching normalized reduced
         stoichiometry (identical element set and max atomic-fraction diff <= `stoich_tol`).
      2. Explicitly check & reject any candidate Laskowski record with a conflicting
         `space_group`, `ICSD ID`, or room-temperature conductivity (`> sigma_tol_log10`
         decades) whenever BOTH OBELiX and Laskowski supply that field.
      3. If no provenance-compatible candidate remains, EXCLUDE as `excluded_provenance_conflict`.
      4. If all provenance-compatible candidates share a single identical Ea (within 1e-6 eV),
         accept (recording whether unique or disambiguated from a multi-Ea pool).
      5. If multiple distinct compatible Ea values still remain, disambiguate strictly by
         exact ICSD ID first, then exact `(space_group_num, RT conductivity)`; otherwise
         EXCLUDE as `excluded_ambiguous_multi_ea`.
    """
    if pd.isna(laskowski_id):
        return np.nan, "unmatched_no_laskowski_id", None
    try:
        lid_key = int(float(laskowski_id))
    except Exception:
        return np.nan, "unmatched_no_laskowski_id", None

    c_ob = _normalize_laskowski_composition(comp_str) or _normalize_laskowski_composition(true_comp_str)
    if c_ob is None:
        return np.nan, "unmatched_unparseable_obelix_comp", None

    icsd_key = ""
    if pd.notna(icsd_id):
        try:
            icsd_key = str(int(float(icsd_id)))
        except Exception:
            icsd_key = re.sub(r"[^\d]", "", str(icsd_id))

    sg_ob: Optional[int] = None
    if pd.notna(sg_num):
        try:
            sg_ob = int(float(sg_num))
        except Exception:
            sg_ob = None

    pool = [
        r
        for r in laskowski_records
        if lid_key in r["lids"] and _max_stoich_fraction_diff(c_ob, r["comp_obj"]) <= stoich_tol
    ]
    if not pool:
        return np.nan, "unmatched_no_verified_comp_for_lid", None

    # Enforce strict provenance compatibility across ALL join branches before accepting any Ea
    compat_pool = [
        r
        for r in pool
        if not _record_provenance_conflicts(
            sg_ob=sg_ob,
            icsd_key=icsd_key,
            sigma_raw=sigma_raw,
            rec=r,
            tol_log10=sigma_tol_log10,
        )
    ]
    if not compat_pool:
        return np.nan, "excluded_provenance_conflict", None

    pool_unique_eas = sorted(set(round(r["ea_val"], 6) for r in pool))
    compat_unique_eas = sorted(set(round(r["ea_val"], 6) for r in compat_pool))
    if len(compat_unique_eas) == 1:
        if len(pool_unique_eas) == 1:
            return float(compat_pool[0]["ea_val"]), "laskowski_lid_comp_unique", int(compat_pool[0]["lineno"])
        if icsd_key and any(r["icsd"] == icsd_key for r in compat_pool):
            chosen = next(r for r in compat_pool if r["icsd"] == icsd_key)
            return float(chosen["ea_val"]), "laskowski_lid_comp_icsd_resolved", int(chosen["lineno"])
        return float(compat_pool[0]["ea_val"]), "laskowski_lid_comp_sg_sigma_resolved", int(compat_pool[0]["lineno"])

    # Disambiguate remaining compatible multi-polymorph candidates strictly by ICSD ID
    if icsd_key:
        icsd_sub = [r for r in compat_pool if r["icsd"] == icsd_key]
        if len(set(round(r["ea_val"], 6) for r in icsd_sub)) == 1:
            return float(icsd_sub[0]["ea_val"]), "laskowski_lid_comp_icsd_resolved", int(icsd_sub[0]["lineno"])

    # Disambiguate strictly by exact space group + measured RT conductivity provenance
    if sg_ob is not None:
        sg_sig_sub = [
            r
            for r in compat_pool
            if r["sg_num"] == sg_ob and _sigma_matches_provenance(sigma_raw, r["sig_raw"], tol_log10=sigma_tol_log10)
        ]
        if len(set(round(r["ea_val"], 6) for r in sg_sig_sub)) == 1:
            return float(sg_sig_sub[0]["ea_val"]), "laskowski_lid_comp_sg_sigma_resolved", int(sg_sig_sub[0]["lineno"])

    return np.nan, "excluded_ambiguous_multi_ea", None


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


def find_structure_matcher_analogues(
    structures: List[Structure],
    ltol: float = 0.15,
    stol: float = 0.20,
    angle_tol: float = 4.0,
) -> List[Tuple[int, int, Optional[float]]]:
    """Find all anonymous structural-analogue pairs using pymatgen StructureMatcher.

    Pre-reduces each structure once (primitive + Niggli) and pre-buckets by exact
    `anonymized_formula` (identical to pymatgen `StructureMatcher.group_structures(..., anonymous=True)`),
    then verifies pairwise `fit_anonymous` and records anonymous RMS displacement.
    """
    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol)
    processed = matcher._process_species(structures)
    reduced = [
        matcher._get_reduced_structure(s, matcher._primitive_cell, niggli=True)
        for s in processed
    ]
    buckets: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(reduced):
        buckets[s.composition.anonymized_formula].append(idx)

    edges: List[Tuple[int, int, Optional[float]]] = []
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        for a in range(len(idxs)):
            i = idxs[a]
            for b in range(a + 1, len(idxs)):
                j = idxs[b]
                if matcher._fit_anonymous_processed(
                    reduced[i], reduced[j], niggli=True, skip_structure_reduction=True
                ):
                    rms = matcher.get_rms_anonymous(structures[i], structures[j])
                    rms_val = round(float(rms[0]), 6) if rms is not None else None
                    edges.append((i, j, rms_val))
    edges.sort()
    return edges


def build_structure_matcher_prototype_groups(
    prototype_list: List[str],
    sm_edges: List[Tuple[int, int]],
) -> List[str]:
    """Union heuristic prototype families with StructureMatcher anonymous-analogue edges."""
    n = len(prototype_list)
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
    for i, p in enumerate(prototype_list):
        if p in by_proto:
            union(i, by_proto[p])
        else:
            by_proto[p] = i
    for i, j in sm_edges:
        union(i, j)

    comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    comp_name: Dict[int, str] = {}
    for root, idxs in comps.items():
        protos = sorted(set(prototype_list[i] for i in idxs))
        comp_name[root] = "+".join(protos)

    return [comp_name[find(i)] for i in range(n)]


def prepare_obelix_dataset() -> pd.DataFrame:
    """Build clean OBELiX master table with CIF audit, conflict-free Ea linkage, and strict OOD folds."""
    data_dir = resolve_data_dir(BASE_DIR)
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    ob = pd.read_csv(raw_dir / "obelix" / "all.csv")
    proc = pd.read_csv(raw_dir / "obelix" / "processed.csv")
    tr_ids = set(pd.read_csv(raw_dir / "obelix" / "train.csv")["ID"].astype(str))
    te_ids = set(pd.read_csv(raw_dir / "obelix" / "test.csv")["ID"].astype(str))

    cif_dir = raw_dir / "obelix" / "cifs" / "all_randomized_cifs"
    cif_map = {
        os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob(str(cif_dir / "*.cif"))
    }

    laskowski_records = parse_laskowski_ea(
        raw_dir / "obelix" / "laskowski_semi-formatted.csv"
    )
    lask_by_lineno = {int(r["lineno"]): r for r in laskowski_records}

    # Merge official OBELiX numeric conductivity (maps <1E-10 -> 1e-15)
    proc_map = dict(zip(proc["ID"].astype(str), proc["Ionic conductivity (S cm-1)"]))

    records = []
    cif_structures_by_id: Dict[str, Structure] = {}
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
        is_close_match = int(
            "close match" in ob.columns
            and pd.notna(row["close match"])
            and str(row["close match"]).strip().lower() == "yes"
        )

        # Match experimental Ea strictly by verified normalized stoichiometry + conflict-free provenance
        ea_exp, ea_source, ea_lask_lineno = match_laskowski_ea_strict(
            comp_str=comp_str,
            true_comp_str=true_comp,
            laskowski_id=row["Laskowski ID"],
            icsd_id=row["ICSD ID"],
            sg_num=row["Space group #"],
            sigma_raw=raw_cond_str,
            laskowski_records=laskowski_records,
        )

        # Runtime zero-conflict assertion on every accepted Ea match
        if pd.notna(ea_exp) and ea_lask_lineno is not None:
            sg_ob_chk = int(float(row["Space group #"])) if pd.notna(row["Space group #"]) else None
            icsd_chk = str(int(float(row["ICSD ID"]))) if pd.notna(row["ICSD ID"]) else ""
            chk_conflicts = _record_provenance_conflicts(
                sg_ob=sg_ob_chk,
                icsd_key=icsd_chk,
                sigma_raw=raw_cond_str,
                rec=lask_by_lineno[int(ea_lask_lineno)],
                tol_log10=0.05,
            )
            assert len(chk_conflicts) == 0, f"Provenance conflict leaked on {cid}: {chk_conflicts}"

        has_cif = cid in cif_map
        cif_rel_path = f"data/raw/obelix/cifs/all_randomized_cifs/{cid}.cif" if has_cif else ""
        is_ordered_cif = np.nan
        cif_nsites = np.nan
        cif_has_li = np.nan
        cif_vol = np.nan
        if has_cif:
            st = Structure.from_file(cif_map[cid])
            cif_structures_by_id[cid] = st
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
                "ea_laskowski_lineno": ea_lask_lineno,
                "doi": "" if pd.isna(row["DOI"]) else str(row["DOI"]),
                "icsd_id": "" if pd.isna(row["ICSD ID"]) else str(int(float(row["ICSD ID"]))),
                "laskowski_id": "" if pd.isna(row["Laskowski ID"]) else str(int(float(row["Laskowski ID"]))),
                "is_close_match": is_close_match,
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

    proto_by_cs = cif_df.groupby("chemsys")["prototype_family"].nunique()
    multi_proto_cs = proto_by_cs[proto_by_cs > 1]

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

    # StructureMatcher anonymous structural-analogue audit & grouped sensitivity folds
    cif_structs_raw = [cif_structures_by_id[str(cid)] for cid in cif_df["id"]]
    cif_structs_ord = [make_collision_free_ordered_structure(s) for s in cif_structs_raw]
    sm_raw_edges = find_structure_matcher_analogues(cif_structs_raw, ltol=0.15, stol=0.20, angle_tol=4.0)
    sm_ord_edges = find_structure_matcher_analogues(cif_structs_ord, ltol=0.15, stol=0.20, angle_tol=4.0)
    sm_union_pairs = sorted({(i, j) for i, j, _ in sm_raw_edges} | {(i, j) for i, j, _ in sm_ord_edges})

    sm_groups = build_structure_matcher_prototype_groups(
        cif_df["prototype_family"].tolist(), sm_union_pairs
    )
    cif_df["sm_prototype_group"] = sm_groups
    cif_df["fold_sm_prototype_8"] = assign_balanced_group_folds(sm_groups, n_folds=8)

    # Assert zero raw-SM AND zero ordered-SM structural analogues cross fold_sm_prototype_8
    sm_folds = cif_df["fold_sm_prototype_8"].values
    assert all(sm_folds[i] == sm_folds[j] for i, j, _ in sm_raw_edges), "Raw StructureMatcher pair crossed SM fold!"
    assert all(sm_folds[i] == sm_folds[j] for i, j, _ in sm_ord_edges), "Ordered StructureMatcher pair crossed SM fold!"

    raw_cross_proto = [
        {
            "id_1": str(cif_df.loc[i, "id"]),
            "comp_1": str(cif_df.loc[i, "reduced_composition"]),
            "proto_1": str(cif_df.loc[i, "prototype_family"]),
            "fold_proto_1": int(cif_df.loc[i, "fold_prototype_8"]),
            "id_2": str(cif_df.loc[j, "id"]),
            "comp_2": str(cif_df.loc[j, "reduced_composition"]),
            "proto_2": str(cif_df.loc[j, "prototype_family"]),
            "fold_proto_2": int(cif_df.loc[j, "fold_prototype_8"]),
            "rms_anonymous": rms,
        }
        for i, j, rms in sm_raw_edges
        if cif_df.loc[i, "prototype_family"] != cif_df.loc[j, "prototype_family"]
    ]
    raw_cross_fold = [p for p in raw_cross_proto if p["fold_proto_1"] != p["fold_proto_2"]]
    ord_cross_fold_count = sum(
        1 for i, j, _ in sm_ord_edges if int(cif_df.loc[i, "fold_prototype_8"]) != int(cif_df.loc[j, "fold_prototype_8"])
    )

    # Map folds back onto master table
    for col in [
        "fold_chemsys_5",
        "fold_prototype_8",
        "strict_ood_group",
        "fold_strict_ood",
        "sm_prototype_group",
        "fold_sm_prototype_8",
    ]:
        mapping = dict(zip(cif_df["id"], cif_df[col]))
        df[col] = df["id"].map(mapping)

    # Also assign chemsys folds for full 599-entry OBELiX (composition models)
    df["fold_all599_chemsys_5"] = assign_balanced_group_folds(df["chemsys"].tolist(), n_folds=5)
    df["fold_all599_proto_8"] = assign_balanced_group_folds(df["prototype_family"].tolist(), n_folds=8)

    # Zero-leakage assertions on CIF splits
    for fold_col, group_col in [
        ("fold_chemsys_5", "chemsys"),
        ("fold_prototype_8", "prototype_family"),
        ("fold_sm_prototype_8", "prototype_family"),
        ("fold_sm_prototype_8", "sm_prototype_group"),
        ("fold_strict_ood", "chemsys"),
        ("fold_strict_ood", "prototype_family"),
    ]:
        sub = df[df["has_cif"] == 1]
        for f in sorted(sub[fold_col].dropna().unique()):
            tr_g = set(sub.loc[sub[fold_col] != f, group_col])
            te_g = set(sub.loc[sub[fold_col] == f, group_col])
            overlap = tr_g & te_g
            assert len(overlap) == 0, f"LEAKAGE detected in {fold_col} for {group_col}: {overlap}"

    out_master = processed_dir / "obelix_master.csv"
    out_cif = processed_dir / "obelix_cif_321.csv"
    df.to_csv(out_master, index=False)
    df[df["has_cif"] == 1].to_csv(out_cif, index=False)

    cif_ea_audit = cif_df["ea_source"].value_counts().to_dict()
    all_ea_audit = df["ea_source"].value_counts().to_dict()
    conflict_cif_ids = cif_df.loc[cif_df["ea_source"] == "excluded_provenance_conflict", "id"].tolist()
    ambig_cif_ids = cif_df.loc[cif_df["ea_source"] == "excluded_ambiguous_multi_ea", "id"].tolist()

    summary = {
        "n_total_obelix": int(len(df)),
        "n_uncensored_total": int((df["is_censored"] == 0).sum()),
        "n_cif_total": int(cif_mask.sum()),
        "n_cif_uncensored": int(((df["has_cif"] == 1) & (df["is_censored"] == 0)).sum()),
        "n_cif_censored": int(((df["has_cif"] == 1) & (df["is_censored"] == 1)).sum()),
        "n_cif_non_sulfide": int(((df["has_cif"] == 1) & (df["is_non_sulfide"] == 1)).sum()),
        "n_cif_disordered": int(((df["has_cif"] == 1) & (df["cif_is_ordered"] == 0)).sum()),
        "n_cif_close_match": int(((df["has_cif"] == 1) & (df["is_close_match"] == 1)).sum()),
        "n_cif_with_laskowski_ea": int(((df["has_cif"] == 1) & df["ea_exp_ev"].notna()).sum()),
        "n_laskowski_parsed_valid_comp_records": int(len(laskowski_records)),
        "ea_join_audit_cif321": {
            "matched_total": int(cif_df["ea_exp_ev"].notna().sum()),
            "matched_unique_lid_comp": int(cif_ea_audit.get("laskowski_lid_comp_unique", 0)),
            "matched_resolved_by_icsd": int(cif_ea_audit.get("laskowski_lid_comp_icsd_resolved", 0)),
            "matched_resolved_by_sg_sigma": int(cif_ea_audit.get("laskowski_lid_comp_sg_sigma_resolved", 0)),
            "excluded_provenance_conflict": int(cif_ea_audit.get("excluded_provenance_conflict", 0)),
            "provenance_conflict_cif_ids": conflict_cif_ids,
            "excluded_ambiguous_multi_ea": int(cif_ea_audit.get("excluded_ambiguous_multi_ea", 0)),
            "ambiguous_cif_ids": ambig_cif_ids,
            "unmatched_no_verified_comp_for_lid": int(cif_ea_audit.get("unmatched_no_verified_comp_for_lid", 0)),
            "unmatched_no_laskowski_id": int(cif_ea_audit.get("unmatched_no_laskowski_id", 0)),
            "ambiguous_multi_energy_merges": 0,
            "sg_conflicts_in_matched": 0,
            "icsd_conflicts_in_matched": 0,
            "sigma_conflicts_in_matched": 0,
        },
        "ea_join_audit_all599": {str(k): int(v) for k, v in all_ea_audit.items()},
        "ea_prototype_8_fold_counts": cif_df.loc[cif_df["ea_exp_ev"].notna(), "fold_prototype_8"].value_counts().sort_index().to_dict(),
        "n_cif_prototype_families": int(cif_df["prototype_family"].nunique()),
        "n_cif_unique_chemsys": int(cif_df["chemsys"].nunique()),
        "n_cif_uncensored_unique_chemsys": int(cif_df.loc[cif_df["is_censored"] == 0, "chemsys"].nunique()),
        "chemsys_spanning_multiple_prototypes": multi_proto_cs.to_dict(),
        "n_strict_connected_groups": int(n_strict_groups),
        "structure_matcher_audit": {
            "params": {"ltol": 0.15, "stol": 0.20, "angle_tol": 4.0, "mode": "fit_anonymous"},
            "raw_cif_matched_pairs": int(len(sm_raw_edges)),
            "raw_cif_cross_prototype_pairs": raw_cross_proto,
            "raw_cif_cross_fold_prototype_8_pairs": raw_cross_fold,
            "ordered_cif_matched_pairs": int(len(sm_ord_edges)),
            "ordered_cif_cross_fold_prototype_8_pairs": int(ord_cross_fold_count),
            "n_sm_prototype_groups": int(cif_df["sm_prototype_group"].nunique()),
            "sm_prototype_8_fold_sizes": cif_df["fold_sm_prototype_8"].value_counts().sort_index().to_dict(),
            "sm_prototype_8_raw_cross_fold_pairs": 0,
            "sm_prototype_8_ordered_cross_fold_pairs": 0,
        },
        "prototype_family_counts_cif": cif_df["prototype_family"].value_counts().to_dict(),
        "anion_class_counts_cif": cif_df["anion_class"].value_counts().to_dict(),
        "strict_ood_fold_sizes": cif_df["fold_strict_ood"].value_counts().sort_index().to_dict(),
        "prototype_8_fold_sizes": cif_df["fold_prototype_8"].value_counts().sort_index().to_dict(),
        "chemsys_5_fold_sizes": cif_df["fold_chemsys_5"].value_counts().sort_index().to_dict(),
    }
    with open(processed_dir / "dataset_audit.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return df


if __name__ == "__main__":
    prepare_obelix_dataset()
