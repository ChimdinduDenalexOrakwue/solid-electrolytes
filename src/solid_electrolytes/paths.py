"""Repository root, data directory, and CIF path resolution helpers.

Works uniformly across:
- Public package layout: `<repo>/src/solid_electrolytes/<module>.py`
- Workspace layout:      `<project>/src/<module>.py`
- Installed wheel / custom working directory via `SOLID_ELECTROLYTES_DATA_DIR`
  or `SOLID_ELECTROLYTES_ROOT`.
"""

from __future__ import annotations

import os
from pathlib import Path


def resolve_project_root(start_file: Path) -> Path:
    """Walk upward from `start_file` (then CWD) to find the project root."""
    env_root = os.environ.get("SOLID_ELECTROLYTES_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    search_roots = (start_file.resolve().parent, Path.cwd().resolve())

    # Pass 1: directory with `data/` plus a clear project marker (`pyproject.toml`, `rust_bvse/`, or `results/`)
    for base in search_roots:
        for candidate in (base, *base.parents):
            if (candidate / "data").is_dir() and (
                (candidate / "pyproject.toml").is_file()
                or (candidate / "rust_bvse").is_dir()
                or (candidate / "results").is_dir()
            ):
                return candidate

    # Pass 2: directory with either `data/` or `pyproject.toml`
    for base in search_roots:
        for candidate in (base, *base.parents):
            if (candidate / "data").is_dir() or (candidate / "pyproject.toml").is_file():
                return candidate

    return start_file.resolve().parent.parent


def resolve_data_dir(project_root: Path) -> Path:
    """Resolve `data/` directory, honoring `SOLID_ELECTROLYTES_DATA_DIR` if set."""
    env_data = os.environ.get("SOLID_ELECTROLYTES_DATA_DIR")
    if env_data:
        return Path(env_data).expanduser().resolve()
    return project_root / "data"


def resolve_cif_path(rel_path: str, project_root: Path, data_dir: Path | None = None) -> Path:
    """Resolve a repository-relative CIF path (e.g. `data/raw/...`), honoring custom `data_dir`."""
    p = Path(rel_path)
    if p.is_absolute():
        return p
    if data_dir is not None:
        parts = p.parts
        if parts and parts[0] == "data":
            candidate = data_dir.joinpath(*parts[1:])
            if candidate.exists():
                return candidate
    return project_root / p
