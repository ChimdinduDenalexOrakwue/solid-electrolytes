"""Solid-State Li+ Battery Electrolytes: 3D Periodic BVSE Percolation & Physics-MLIP Engine."""

from __future__ import annotations

__version__ = "0.1.0"

from .data_prep import canonical_chemsys, classify_anion_chemistry
from .mlip_features import make_collision_free_ordered_structure
from .stability_screen import audit_electrochemical_and_air_stability
from .transport_physics import (
    RUST_BIN,
    SoftBVTables,
    compute_sublattice_and_chemistry_physics,
    extract_transport_physics_for_structures,
    find_rust_bvse_bin,
    infer_element_oxidation_states,
    run_rust_bvse_batch,
    structure_to_rust_payload,
)

__all__ = [
    "__version__",
    "RUST_BIN",
    "SoftBVTables",
    "audit_electrochemical_and_air_stability",
    "canonical_chemsys",
    "classify_anion_chemistry",
    "compute_sublattice_and_chemistry_physics",
    "extract_transport_physics_for_structures",
    "find_rust_bvse_bin",
    "infer_element_oxidation_states",
    "make_collision_free_ordered_structure",
    "run_rust_bvse_batch",
    "structure_to_rust_payload",
]
