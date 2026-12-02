# Raw Public Input Provenance (`data/raw/obelix/`)

All five raw tabular input files required by `solid_electrolytes.data_prep` are archived directly in this directory (total `354 KB`) with SHA-256 verification in `SHA256SUMS.txt` so a clean repository clone reproduces `data/processed/obelix_master.csv`, `data/processed/obelix_cif_321.csv`, and `data/processed/dataset_audit.json` end-to-end without external downloads.

## Upstream Sources & Licenses

1. **OBELiX (NRC-Mila)** — `all.csv`, `processed.csv`, `train.csv`, `test.csv`, and `cifs/all_randomized_cifs/*.cif`
   - Repository: `https://github.com/NRC-Mila/OBELiX`
   - Upstream commit pinned: `4eaac889809dd489e3bae468c45d5c0e02b9147a` (2025-11-27)
   - License: **CC-BY-4.0**
   - Citation: F. Therrien et al., *OBELiX: A Curated Dataset of Crystal Structures and Experimentally Measured Ionic Conductivities for Lithium Solid-State Electrolytes*, Digital Discovery (2025). DOI: `10.1039/D5DD00077G`.
   - Note: Public CIFs in `all_randomized_cifs/` incorporate symmetry-preserving coordinate perturbations applied upstream by the OBELiX authors.

2. **Laskowski et al. (2023) Activation Energy SI Table** — `laskowski_semi-formatted.csv`
   - Archived upstream in `NRC-Mila/OBELiX` (`data/misc/laskowski_semi-formatted.csv`)
   - Citation: F. A. L. Laskowski et al., *Identification of potential solid-state Li-ion conductors with semi-supervised learning*, Energy Environ. Sci. **16**, 1264–1276 (2023). DOI: `10.1039/D2EE03499A`.

## Integrity Check

```bash
(cd data/raw/obelix && shasum -a 256 -c SHA256SUMS.txt)
```
