"""Thermodynamic, Electrochemical Voltage Window, and Air/Moisture Stability Auditor.

Implements first-principles physical chemistry screening for solid-state Li+ electrolytes:
1. Air/moisture & H2S-free chemical filter (strictly excluding toxic H2S-evolving sulfides
   and selenides, plus flagging radioactive/precious/redox-unstable elements).
2. Cathode oxidation limit V_ox (V vs Li/Li+) governed by the lowest-oxidation-potential
   anion in the crystal framework, calibrated to Zhu, He & Mo (ACS AMI 2015 / JMCA 2016)
   and Richards et al. (Chem. Mater. 2016) DFT grand-potential phase diagrams.
3. Anode reduction limit V_red (V vs Li/Li+) governed by the highest-reduction-potential
   framework cation (against Li metal at 0 V vs Li/Li+).
4. Electronic insulation (DFT band gap >= 2.0 eV) and thermodynamic hull stability
   (E_hull <= 0.05 eV/atom) screening.
"""

from __future__ import annotations

from typing import Dict, Set, Tuple
from pymatgen.core import Composition

# Cathode oxidation stability limit V_ox (V vs Li/Li+) by anion chemistry
# Grounded in Zhu, He & Mo (ACS Appl. Mater. Interfaces 2015, 7, 23685) & Richards et al. (Chem. Mater. 2016)
ANION_OXIDATION_LIMIT_V: Dict[str, float] = {
    "F": 6.05,     # LiF ~ 6.4 V; fluorides > 5.5-6.2 V
    "Cl": 4.25,    # Li3YCl6 / Li3InCl6 / Li2ZrCl6 ~ 4.21-4.35 V
    "O_poly": 4.25,# Polyanion oxides (PO4, BO3, SiO4, SO4): ~4.1-4.5 V
    "O": 3.70,     # Simple oxides (e.g. LLZO ~ 2.91-3.6 V kinetic/thermo, oxyhalides ~4.0-4.3 V)
    "Br": 3.15,    # Li3YBr6 ~ 3.15 V
    "I": 2.60,     # LiI ~ 2.8 V, iodides ~ 2.4-2.7 V
    "S": 2.20,     # Sulfides (LGPS/argyrodites): 2.1-2.3 V
    "Se": 1.95,    # Selenides: < 2.0 V
    "Te": 1.70,
    "H": 2.10,     # Borohydrides (LiBH4): ~2.0-2.2 V
    "N": 0.44,     # Li3N: 0.44 V
}

# Anode reduction potential V_red (V vs Li/Li+) of framework cations against Li metal (0 V)
# Lower is MORE stable against Li metal (0.0 = thermodynamically stable vs Li0)
CATION_REDUCTION_LIMIT_V: Dict[str, float] = {
    # Alkali / alkaline-earth / rare-earth / early d0 cations stable near 0 V vs Li/Li+
    "Li": 0.00, "Be": 0.00, "Mg": 0.00, "Ca": 0.00, "Sr": 0.00, "Ba": 0.00,
    "Y": 0.00, "La": 0.00, "Ce": 0.05, "Pr": 0.05, "Nd": 0.05, "Sm": 0.05,
    "Gd": 0.05, "Tb": 0.05, "Dy": 0.05, "Ho": 0.05, "Er": 0.05, "Tm": 0.05,
    "Yb": 0.10, "Lu": 0.05, "Sc": 0.05, "Na": 0.00, "K": 0.00, "Rb": 0.00, "Cs": 0.00,
    # Moderately Li-metal-tolerant (0.05 - 0.85 V; often form passivating or kinetic SEI)
    "Zr": 0.05, "Hf": 0.05, "Al": 0.30, "B": 0.15, "Si": 0.45, "Ta": 0.80,
    # Reducible cations (require interlayer vs Li metal, or Li-In / graphite anode)
    "P": 1.50, "Nb": 1.45, "Ge": 1.60, "Ti": 1.75, "Ga": 1.70, "Zn": 1.40,
    "Sn": 1.90, "In": 2.38, "Sb": 2.10, "Bi": 2.25, "W": 1.85, "Mo": 2.00,
    "V": 2.35, "Cr": 2.10, "Mn": 2.20, "Fe": 2.30, "Co": 2.50, "Ni": 2.60,
    "Cu": 2.70, "Ag": 2.80, "Cd": 2.10, "Pb": 2.05, "As": 2.20, "C": 0.80,
}

# Polyanion network-formers that stabilize O2- against oxidation
POLYANION_FORMERS: Set[str] = {"P", "B", "Si", "S", "Ge", "As"}

# Elements excluded for practical EV/grid H2S-free non-sulfide deployment
CHALCOGENS_H2S_HAZARD: Set[str] = {"S", "Se", "Te"}
RADIOACTIVE_OR_TOXIC: Set[str] = {
    "Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu",
    "Am", "Cm", "Bk", "Cf", "Hg", "Tl", "Cd", "Pb", "As", "Be", "Os", "Cr",
}
PRECIOUS_ELEMENTS: Set[str] = {"Au", "Ag", "Pt", "Pd", "Rh", "Ir", "Ru", "Re"}


def audit_electrochemical_and_air_stability(
    formula_str: str,
    e_hull_ev: float | None = None,
    band_gap_ev: float | None = None,
) -> Dict[str, float | int | str]:
    """Compute first-principles electrochemical window, air/H2S safety, and stability scores."""
    comp = Composition(formula_str)
    els = {el.symbol for el in comp.elements}
    fracs = {el.symbol: float(comp.get_atomic_fraction(el)) for el in comp.elements}

    # 1. H2S / Sulfide / Air-stability classification
    has_chalc = bool(els & CHALCOGENS_H2S_HAZARD)
    has_hal = bool(els & {"F", "Cl", "Br", "I"})
    has_o = "O" in els
    has_h = "H" in els
    has_b = "B" in els
    has_n = "N" in els

    if has_chalc:
        electrolyte_class = "sulfide_chalcogenide"
    elif has_hal and has_o:
        electrolyte_class = "oxyhalide"
    elif has_hal:
        electrolyte_class = "halide"
    elif has_h and has_b:
        electrolyte_class = "borohydride"
    elif has_o:
        electrolyte_class = "oxide"
    elif has_n:
        electrolyte_class = "nitride"
    else:
        electrolyte_class = "other_non_sulfide"

    is_h2s_free = int(not has_chalc)
    is_nontoxic_earth_abundant = int(
        not bool(els & RADIOACTIVE_OR_TOXIC) and not bool(els & PRECIOUS_ELEMENTS)
    )

    # 2. Cathode Oxidation Limit V_ox (limited by most easily oxidized anion present)
    ox_candidates = []
    if "S" in els:
        ox_candidates.append(ANION_OXIDATION_LIMIT_V["S"])
    if "Se" in els:
        ox_candidates.append(ANION_OXIDATION_LIMIT_V["Se"])
    if "Te" in els:
        ox_candidates.append(ANION_OXIDATION_LIMIT_V["Te"])
    if "N" in els:
        ox_candidates.append(ANION_OXIDATION_LIMIT_V["N"])
    if "I" in els:
        ox_candidates.append(ANION_OXIDATION_LIMIT_V["I"])
    if "Br" in els:
        ox_candidates.append(ANION_OXIDATION_LIMIT_V["Br"])
    if "H" in els and not has_o:
        ox_candidates.append(ANION_OXIDATION_LIMIT_V["H"])
    if "O" in els:
        # Polyanion oxides (PO4, BO3, SiO4) or oxyfluorides/oxychlorides stabilize O2-
        if bool(els & POLYANION_FORMERS) or ("F" in els) or ("Cl" in els):
            ox_candidates.append(ANION_OXIDATION_LIMIT_V["O_poly"])
        else:
            ox_candidates.append(ANION_OXIDATION_LIMIT_V["O"])
    if "Cl" in els:
        ox_candidates.append(ANION_OXIDATION_LIMIT_V["Cl"])
    if "F" in els:
        ox_candidates.append(ANION_OXIDATION_LIMIT_V["F"])

    v_ox = float(min(ox_candidates)) if ox_candidates else 3.5

    # 3. Anode Reduction Limit V_red (limited by most reducible framework cation)
    # Note: polyanion P in PO4 is harder to reduce (~1.5 V) than elemental P, already accounted for
    anion_set = {"F", "Cl", "Br", "I", "O", "S", "Se", "Te", "N"}
    cat_els = [e for e in els if e not in anion_set and e != "Li"]
    if cat_els:
        v_red = float(max(CATION_REDUCTION_LIMIT_V.get(e, 1.5) for e in cat_els))
    else:
        v_red = 0.0

    # Electrochemical stability window (V)
    ecw_v = float(max(0.0, v_ox - v_red))
    cathode_stable_4p2v = int(v_ox >= 4.20)
    li_metal_compatible = int(v_red <= 0.85)

    # Elemental-rule moisture-handling tier estimate (NOT measured physical stability:
    # 0=H2S hazard, 1=est. inert-handling iodide/bromide/hydride,
    # 2=est. dry-room chloride/oxychloride, 3=est. ambient-air oxide/fluoride/oxyfluoride)
    if has_chalc or has_n:
        air_stability_tier = 0
    elif has_h and not has_o:
        air_stability_tier = 1
    elif ("I" in els) or ("Br" in els):
        air_stability_tier = 1
    elif "Cl" in els and not has_o:
        air_stability_tier = 2
    elif "Cl" in els and has_o:
        air_stability_tier = 2  # oxyhalides: improved hydrolysis resistance vs pure chlorides
    else:
        air_stability_tier = 3  # oxides / fluorides / oxyfluorides

    # Thermodynamic & electronic screening flags (when DFT data provided)
    thermo_stable = int(e_hull_ev is not None and e_hull_ev <= 0.05) if e_hull_ev is not None else -1
    electronic_insulator = int(band_gap_ev is not None and band_gap_ev >= 2.0) if band_gap_ev is not None else -1

    return {
        "electrolyte_class": electrolyte_class,
        "is_h2s_free": is_h2s_free,
        "is_nontoxic_earth_abundant": is_nontoxic_earth_abundant,
        "air_stability_tier": air_stability_tier,
        "v_red_vs_li": round(v_red, 3),
        "v_ox_vs_li": round(v_ox, 3),
        "ecw_window_v": round(ecw_v, 3),
        "cathode_stable_4p2v": cathode_stable_4p2v,
        "li_metal_compatible": li_metal_compatible,
        "thermo_stable_50mev": thermo_stable,
        "electronic_insulator_2ev": electronic_insulator,
    }
