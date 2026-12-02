# Raw Public Input Provenance (`data/raw/obelix/`)

All five raw tabular input files required by `solid_electrolytes.data_prep` are archived directly in this directory (total `354 KB`) with SHA-256 verification in `SHA256SUMS.txt` so a clean repository clone reproduces `data/processed/obelix_master.csv`, `data/processed/obelix_cif_321.csv`, and `data/processed/dataset_audit.json` end-to-end without external downloads.

## Upstream Sources & Licenses

1. **OBELiX (NRC-Mila)** — `all.csv`, `processed.csv`, `train.csv`, `test.csv`, and `cifs/all_randomized_cifs/*.cif`
   - Repository: `https://github.com/NRC-Mila/OBELiX`
   - Pinned upstream commit (`2025-11-27`): `https://github.com/NRC-Mila/OBELiX/tree/4eaac889809dd489e3bae468c45d5c0e02b9147a`
   - Upstream raw tabular files & CIF directory at pinned commit (byte-identical to local `SHA256SUMS.txt`):
     - `https://raw.githubusercontent.com/NRC-Mila/OBELiX/4eaac889809dd489e3bae468c45d5c0e02b9147a/data/downloads/all.csv`
     - `https://raw.githubusercontent.com/NRC-Mila/OBELiX/4eaac889809dd489e3bae468c45d5c0e02b9147a/data/processed.csv`
     - `https://raw.githubusercontent.com/NRC-Mila/OBELiX/4eaac889809dd489e3bae468c45d5c0e02b9147a/data/downloads/train.csv`
     - `https://raw.githubusercontent.com/NRC-Mila/OBELiX/4eaac889809dd489e3bae468c45d5c0e02b9147a/data/downloads/test.csv`
     - `https://github.com/NRC-Mila/OBELiX/tree/4eaac889809dd489e3bae468c45d5c0e02b9147a/data/randomized_cifs`
   - License: **CC-BY-4.0**
   - Citation: F. Therrien et al., *OBELiX: a curated dataset of crystal structures and experimentally measured ionic conductivities for lithium solid-state electrolytes*, Digital Discovery **5**(2), 910–918 (2026). DOI: `10.1039/D5DD00441A` (Crossref metadata: `https://api.crossref.org/works/10.1039/D5DD00441A`; arXiv preprint: `https://arxiv.org/abs/2502.14234`).
   - Note: Public CIFs in `all_randomized_cifs/` incorporate symmetry-preserving coordinate perturbations applied upstream by the OBELiX authors.

2. **Laskowski et al. (2023) Activation Energy SI Table** — `laskowski_semi-formatted.csv`
   - Upstream raw file at pinned commit (preserving NRC-Mila's original upstream filename spelling `laskowski_semi-fromatted.csv`, archived locally as `laskowski_semi-formatted.csv` with identical SHA-256 `606926c22779b71b82d98f833cfde8e31d540739decee3ff872f779902f75e61`):
     `https://raw.githubusercontent.com/NRC-Mila/OBELiX/4eaac889809dd489e3bae468c45d5c0e02b9147a/data/misc/laskowski_semi-fromatted.csv`
   - Citation: F. A. L. Laskowski et al., *Identification of potential solid-state Li-ion conductors with semi-supervised learning*, Energy Environ. Sci. **16**(3), 1264–1276 (2023). DOI: `10.1039/D2EE03499A` (Crossref metadata: `https://api.crossref.org/works/10.1039/D2EE03499A`).

## Integrity Check

```bash
(cd data/raw/obelix && shasum -a 256 -c SHA256SUMS.txt)
```
