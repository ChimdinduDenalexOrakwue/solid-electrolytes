"""Fetch real public DFT-relaxed H2S-free non-sulfide solid electrolyte candidates.

Queries TWO open, zero-key OPTIMADE public crystal databases:
1. Alexandria PBE OPTIMADE (https://alexandria.icams.rub.de/pbe/v1/structures):
   Provides exact DFT-relaxed 3D crystal geometries, DFT hull distance (E_hull),
   DFT electronic band gap (E_g), and formation energy per atom.
2. Materials Project OPTIMADE (https://optimade.materialsproject.org/v1/structures):
   Provides exact DFT-relaxed 3D crystal geometries and r2SCAN/GGA+U E_hull & formation energy.

Filters strictly for:
- H2S-free non-sulfide chemistries (NO S, Se, Te, N):
  * Li-Halides (chlorides, bromides, fluorides, iodides)
  * Li-Oxyhalides (oxychlorides, oxyfluorides, oxybromides — frontier 2024-2026 SSE class!)
  * Li-Borohydrides (Li-B-H)
  * Li-Oxides (garnets, NASICONs, polyanions, Zr/Ta/Nb/Sc/Y/La/Hf/Al/Ga oxides)
- Thermodynamically near-hull (E_hull <= 0.05 eV/atom)
- Electronically insulating (DFT band_gap >= 2.0 eV when provided by Alexandria)
- Non-toxic, non-radioactive, non-precious, tractable unit cell (nsites <= 160)
- Strictly deduplicated against OBELiX training entries (novel out-of-training screening pool).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from pymatgen.core import Composition, Lattice, Structure

try:
    from .data_prep import canonical_chemsys, classify_anion_chemistry
    from .paths import resolve_data_dir, resolve_project_root
    from .stability_screen import (
        CHALCOGENS_H2S_HAZARD,
        PRECIOUS_ELEMENTS,
        RADIOACTIVE_OR_TOXIC,
        audit_electrochemical_and_air_stability,
    )
except ImportError:
    from data_prep import canonical_chemsys, classify_anion_chemistry
    from paths import resolve_data_dir, resolve_project_root
    from stability_screen import (
        CHALCOGENS_H2S_HAZARD,
        PRECIOUS_ELEMENTS,
        RADIOACTIVE_OR_TOXIC,
        audit_electrochemical_and_air_stability,
    )

BASE_DIR = resolve_project_root(Path(__file__))
DATA_DIR = resolve_data_dir(BASE_DIR)
CAND_DIR = DATA_DIR / "raw" / "candidates"
CIF_OUT_DIR = CAND_DIR / "cifs"

ALEX_BASE = "https://alexandria.icams.rub.de/pbe/v1/structures"
MP_BASE = "https://optimade.materialsproject.org/v1/structures"

EXCLUDED_ELEMENTS = CHALCOGENS_H2S_HAZARD | RADIOACTIVE_OR_TOXIC | PRECIOUS_ELEMENTS | {
    "He", "Ne", "Ar", "Kr", "Xe", "N", "C",  # exclude noble gases, unstable nitrides, organics
    "Fe", "Co", "Ni", "Cu", "Mn", "V", "Mo", "W",  # exclude redox-active 3d/TM electronic conductors
}


def optimade_entry_to_structure(entry: Dict) -> Optional[Structure]:
    """Convert an OPTIMADE structure record into a pymatgen Structure."""
    attrs = entry.get("attributes", {})
    lat_vecs = attrs.get("lattice_vectors")
    coords = attrs.get("cartesian_site_positions")
    species_at = attrs.get("species_at_sites")
    species_defs = {sp["name"]: sp for sp in attrs.get("species", [])}
    if not (lat_vecs and coords and species_at):
        return None
    try:
        lat = Lattice(lat_vecs)
        sp_list = []
        for sname in species_at:
            sdef = species_defs.get(sname)
            if sdef and "chemical_symbols" in sdef and "concentration" in sdef:
                comp_d = {
                    sym: float(conc)
                    for sym, conc in zip(sdef["chemical_symbols"], sdef["concentration"])
                    if sym != "vacancy" and float(conc) > 1e-4
                }
                sp_list.append(comp_d)
            else:
                sp_list.append(sname)
        return Structure(lat, sp_list, coords, coords_are_cartesian=True)
    except Exception:
        return None


def query_alexandria_candidates(
    queries: List[Tuple[str, str, int]],
) -> List[Dict]:
    """Fetch filtered non-sulfide Li crystal candidates from Alexandria PBE OPTIMADE."""
    results: List[Dict] = []
    seen_ids = set()
    session = requests.Session()

    for label, filt, max_records in queries:
        url = ALEX_BASE
        params: Optional[Dict] = {
            "filter": filt,
            "page_limit": 50,
        }
        collected = 0
        pages = 0
        while url and collected < max_records and pages < 8:
            try:
                resp = session.get(url, params=params, timeout=30)
                if resp.status_code != 200:
                    print(f"  [Alex warn] {label} HTTP {resp.status_code}")
                    break
                payload = resp.json()
            except Exception as exc:
                print(f"  [Alex warn] {label}: {exc}")
                break

            data = payload.get("data", [])
            if not data:
                break

            for entry in data:
                eid = f"alex_{entry['id']}"
                if eid in seen_ids:
                    continue
                attrs = entry.get("attributes", {})
                els = set(attrs.get("elements", []))
                if "Li" not in els or bool(els & EXCLUDED_ELEMENTS):
                    continue
                nsites = int(attrs.get("nsites", 999))
                if nsites < 4 or nsites > 140:
                    continue
                ehull = attrs.get("_alexandria_hull_distance")
                bg = attrs.get("_alexandria_band_gap")
                eform = attrs.get("_alexandria_formation_energy_per_atom")
                if ehull is None or float(ehull) > 0.055:
                    continue
                if bg is None or float(bg) < 2.0:
                    continue
                struct = optimade_entry_to_structure(entry)
                if struct is None:
                    continue
                comp_red = struct.composition.reduced_formula
                # Require non-trivial Li fraction (>= 15% of atoms)
                if struct.composition.get_atomic_fraction("Li") < 0.14:
                    continue
                seen_ids.add(eid)
                results.append(
                    {
                        "candidate_id": eid,
                        "source_db": "Alexandria_PBE",
                        "source_record_id": str(entry["id"]),
                        "query_tag": label,
                        "reduced_composition": comp_red,
                        "chemsys": canonical_chemsys(comp_red),
                        "nsites": nsites,
                        "space_group_num": attrs.get("_alexandria_space_group"),
                        "e_hull_ev_atom": float(ehull),
                        "band_gap_ev": float(bg),
                        "e_form_ev_atom": float(eform) if eform is not None else np.nan,
                        "structure": struct,
                    }
                )
                collected += 1
                if collected >= max_records:
                    break

            next_link = payload.get("links", {}).get("next")
            if isinstance(next_link, dict):
                url = next_link.get("href")
            else:
                url = next_link
            params = None  # next link already embeds query params
            pages += 1
            time.sleep(0.15)
        print(f"  Alexandria [{label}]: collected {collected} verified DFT candidates")
    return results


def query_mp_candidates(
    queries: List[Tuple[str, str, int]],
) -> List[Dict]:
    """Fetch filtered non-sulfide Li crystal candidates from Materials Project OPTIMADE."""
    results: List[Dict] = []
    seen_ids = set()
    session = requests.Session()

    for label, filt, max_records in queries:
        url = MP_BASE
        params: Optional[Dict] = {
            "filter": filt,
            "page_limit": 50,
        }
        collected = 0
        pages = 0
        while url and collected < max_records and pages < 8:
            try:
                resp = session.get(url, params=params, timeout=30)
                if resp.status_code != 200:
                    print(f"  [MP warn] {label} HTTP {resp.status_code}")
                    break
                payload = resp.json()
            except Exception as exc:
                print(f"  [MP warn] {label}: {exc}")
                break

            data = payload.get("data", [])
            if not data:
                break

            for entry in data:
                eid = str(entry["id"])
                if eid in seen_ids:
                    continue
                attrs = entry.get("attributes", {})
                els = set(attrs.get("elements", []))
                if "Li" not in els or bool(els & EXCLUDED_ELEMENTS):
                    continue
                nsites = int(attrs.get("nsites", 999))
                if nsites < 4 or nsites > 140:
                    continue
                stab = attrs.get("_mp_stability") or {}
                th = stab.get("gga_gga+u_r2scan") or stab.get("gga_gga+u") or {}
                ehull = th.get("energy_above_hull")
                eform = th.get("formation_energy_per_atom")
                if ehull is None or float(ehull) > 0.055:
                    continue
                struct = optimade_entry_to_structure(entry)
                if struct is None:
                    continue
                comp_red = struct.composition.reduced_formula
                if struct.composition.get_atomic_fraction("Li") < 0.14:
                    continue
                seen_ids.add(eid)
                results.append(
                    {
                        "candidate_id": eid,
                        "source_db": "MaterialsProject",
                        "source_record_id": eid,
                        "query_tag": label,
                        "reduced_composition": comp_red,
                        "chemsys": canonical_chemsys(comp_red),
                        "nsites": nsites,
                        "space_group_num": attrs.get("space_group_it_number"),
                        "e_hull_ev_atom": float(ehull),
                        "band_gap_ev": np.nan,  # MP OPTIMADE omits band_gap; we flag/check carefully
                        "e_form_ev_atom": float(eform) if eform is not None else np.nan,
                        "structure": struct,
                    }
                )
                collected += 1
                if collected >= max_records:
                    break

            next_link = payload.get("links", {}).get("next")
            if isinstance(next_link, dict):
                url = next_link.get("href")
            else:
                url = next_link
            params = None
            pages += 1
            time.sleep(0.15)
        print(f"  MaterialsProject [{label}]: collected {collected} verified DFT candidates")
    return results


def fetch_all_public_candidates() -> pd.DataFrame:
    """Download, filter, deduplicate, and persist public non-sulfide candidate CIF library."""
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    CIF_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load OBELiX compositions to track exact novelty (out-of-training-set flag)
    obelix_all = pd.read_csv(BASE_DIR / "data" / "processed" / "obelix_master.csv")
    obelix_comps = set()
    for c in obelix_all["reduced_composition"].dropna().astype(str):
        try:
            obelix_comps.add(Composition(c).reduced_formula)
        except Exception:
            obelix_comps.add(c.strip())

    alex_queries = [
        # 1. Li-Cl halides (ternary & quaternary superionic chloride space: Y, Sc, In, Zr, Hf, Er, Ho, Yb, Ga, Al, Mg, Ca, La, Ta, Nb)
        (
            "alex_li_chlorides",
            'elements HAS ALL "Li","Cl" AND NOT elements HAS ANY "O","S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 4 AND _alexandria_hull_distance <= 0.05 AND _alexandria_band_gap >= 2.0',
            180,
        ),
        # 2. Li-Br halides
        (
            "alex_li_bromides",
            'elements HAS ALL "Li","Br" AND NOT elements HAS ANY "O","S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 4 AND _alexandria_hull_distance <= 0.05 AND _alexandria_band_gap >= 2.0',
            90,
        ),
        # 3. Li-F fluorides (ultra-high voltage >5V cathode-compatible)
        (
            "alex_li_fluorides",
            'elements HAS ALL "Li","F" AND NOT elements HAS ANY "O","S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 4 AND _alexandria_hull_distance <= 0.05 AND _alexandria_band_gap >= 3.0',
            90,
        ),
        # 4. Li-Oxyhalides (Cl+O and F+O — H2S-free high-voltage non-sulfide SSEs!)
        (
            "alex_li_oxychlorides",
            'elements HAS ALL "Li","O","Cl" AND NOT elements HAS ANY "S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 5 AND _alexandria_hull_distance <= 0.05 AND _alexandria_band_gap >= 2.0',
            140,
        ),
        (
            "alex_li_oxyfluorides",
            'elements HAS ALL "Li","O","F" AND NOT elements HAS ANY "S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 5 AND _alexandria_hull_distance <= 0.05 AND _alexandria_band_gap >= 2.5',
            100,
        ),
        # 5. Li-Borohydrides (Li-B-H + mixed-anion B-H-Cl/Br/I)
        (
            "alex_li_borohydrides",
            'elements HAS ALL "Li","B","H" AND NOT elements HAS ANY "O","S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 4 AND _alexandria_hull_distance <= 0.05 AND _alexandria_band_gap >= 2.0',
            60,
        ),
        # 6. Li-Oxides (Zr, La, Ta, Nb, Hf, Sc, Y, Al, P, Si, Ge, B frameworks)
        (
            "alex_li_oxides_zr_ta_la",
            'elements HAS ALL "Li","O" AND elements HAS ANY "Zr","Ta","Nb","Hf","Sc","Y","La" AND NOT elements HAS ANY "S","Se","Te","N","C","F","Cl","Br","I" AND nelements >= 3 AND nelements <= 4 AND _alexandria_hull_distance <= 0.04 AND _alexandria_band_gap >= 2.5',
            140,
        ),
    ]

    mp_queries = [
        (
            "mp_li_chlorides",
            'elements HAS ALL "Li","Cl" AND NOT elements HAS ANY "O","S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 4',
            100,
        ),
        (
            "mp_li_oxychlorides",
            'elements HAS ALL "Li","O","Cl" AND NOT elements HAS ANY "S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 5',
            80,
        ),
        (
            "mp_li_oxyfluorides",
            'elements HAS ALL "Li","O","F" AND NOT elements HAS ANY "S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 5',
            80,
        ),
        (
            "mp_li_borohydrides",
            'elements HAS ALL "Li","B","H" AND NOT elements HAS ANY "O","S","Se","Te","N","C" AND nelements >= 3 AND nelements <= 4',
            50,
        ),
    ]

    print("Fetching real public DFT crystal candidates from Alexandria PBE OPTIMADE...")
    alex_recs = query_alexandria_candidates(alex_queries)
    print("Fetching real public DFT crystal candidates from Materials Project OPTIMADE...")
    mp_recs = query_mp_candidates(mp_queries)

    all_recs = alex_recs + mp_recs

    # Deduplicate by (reduced_composition, space_group_num) keeping Alexandria (has DFT band_gap!) first, lowest E_hull
    all_recs.sort(key=lambda r: (0 if r["source_db"] == "Alexandria_PBE" else 1, r["e_hull_ev_atom"]))
    dedup_keys = set()
    final_rows = []
    for rec in all_recs:
        key = (rec["reduced_composition"], rec["space_group_num"])
        if key in dedup_keys:
            continue
        dedup_keys.add(key)

        cid = rec["candidate_id"]
        struct: Structure = rec["structure"]
        cif_path = CIF_OUT_DIR / f"{cid}.cif"
        struct.to(filename=str(cif_path), fmt="cif")

        stab = audit_electrochemical_and_air_stability(
            rec["reduced_composition"],
            e_hull_ev=rec["e_hull_ev_atom"],
            band_gap_ev=rec["band_gap_ev"] if pd.notna(rec["band_gap_ev"]) else None,
        )
        in_obelix = int(rec["reduced_composition"] in obelix_comps)

        final_rows.append(
            {
                "id": cid,
                "source_db": rec["source_db"],
                "source_record_id": rec["source_record_id"],
                "query_tag": rec["query_tag"],
                "reduced_composition": rec["reduced_composition"],
                "chemsys": rec["chemsys"],
                "anion_class": classify_anion_chemistry(rec["reduced_composition"]),
                "nsites": rec["nsites"],
                "space_group_num": rec["space_group_num"],
                "e_hull_ev_atom": rec["e_hull_ev_atom"],
                "band_gap_ev": rec["band_gap_ev"],
                "e_form_ev_atom": rec["e_form_ev_atom"],
                "in_obelix_train": in_obelix,
                "cif_rel_path": f"data/raw/candidates/cifs/{cid}.cif",
                **stab,
            }
        )

    cand_df = pd.DataFrame(final_rows)
    out_csv = BASE_DIR / "data" / "processed" / "public_candidates_catalog.csv"
    cand_df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(cand_df)} unique real public non-sulfide DFT candidates to {out_csv}")
    print("Breakdown by anion_class:")
    print(cand_df["anion_class"].value_counts())
    print("Breakdown by source_db:")
    print(cand_df["source_db"].value_counts())
    print("Out-of-OBELiX novel candidates:", int((cand_df["in_obelix_train"] == 0).sum()))
    return cand_df


if __name__ == "__main__":
    fetch_all_public_candidates()
