"""End-to-end PyTorch Crystal Graph Convolutional Neural Network (CGCNN) Baseline.

Implements Xie & Grossman (Phys. Rev. Lett. 120, 145301, 2018) gated crystal graph
convolutions on periodic 3D crystal graphs built directly from CIF structures.
Trained strictly inside each OOD CV training fold (zero leakage) with early stopping
on an internal validation subset split by group/random seed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from pymatgen.core import Element, Structure

os.environ.setdefault("OMP_NUM_THREADS", "4")
torch.set_num_threads(4)


@dataclass
class CrystalGraph:
    """Compact tensor representation of a periodic 3D crystal graph."""

    node_x: torch.Tensor        # (N, F_node)
    edge_src: torch.Tensor      # (E,)
    edge_dst: torch.Tensor      # (E,)
    edge_attr: torch.Tensor     # (E, F_edge)
    is_li_mask: torch.Tensor    # (N,) float mask


def _atom_feature_vector(sym: str, occ: float) -> List[float]:
    el = Element(sym)
    z = float(el.Z) / 100.0
    group = float(el.group) / 18.0
    row = float(el.row) / 7.0
    en = float(el.X or 1.8) / 4.0
    rad = float(el.atomic_radius or 1.3) / 2.6
    mass = float(el.atomic_mass) / 240.0
    is_li = 1.0 if sym == "Li" else 0.0
    is_anion = 1.0 if sym in {"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N"} else 0.0
    is_hal = 1.0 if sym in {"F", "Cl", "Br", "I"} else 0.0
    is_chalc = 1.0 if sym in {"S", "Se", "Te"} else 0.0
    is_o = 1.0 if sym == "O" else 0.0
    return [z, group, row, en, rad, mass, occ, is_li, is_anion, is_hal, is_chalc, is_o]


def structure_to_crystal_graph(
    struct: Structure,
    cutoff: float = 5.0,
    max_neighbors: int = 8,
    n_rbf: int = 32,
) -> CrystalGraph:
    """Build a periodic crystal graph (Gaussian RBF edges + elemental/occupancy node features)."""
    node_feats = []
    li_mask = []
    for site in struct:
        sp, occ = max(site.species.items(), key=lambda x: x[1])
        node_feats.append(_atom_feature_vector(sp.symbol, float(occ)))
        li_mask.append(1.0 if sp.symbol == "Li" else 0.0)

    n_nodes = len(node_feats)
    centers = np.linspace(0.5, cutoff, n_rbf, dtype=np.float32)
    gamma = 1.0 / (0.35 ** 2)

    srcs: List[int] = []
    dsts: List[int] = []
    dists: List[float] = []

    all_nbs = struct.get_all_neighbors(r=cutoff, include_index=True)
    for i, nbs in enumerate(all_nbs):
        nbs_sorted = sorted(
            [nb for nb in nbs if nb.nn_distance > 0.3],
            key=lambda x: x.nn_distance,
        )[:max_neighbors]
        for nb in nbs_sorted:
            srcs.append(i)
            dsts.append(int(nb.index))
            dists.append(float(nb.nn_distance))

    if not srcs:
        for i in range(n_nodes):
            srcs.append(i)
            dsts.append(i)
            dists.append(2.0)

    d_arr = np.asarray(dists, dtype=np.float32)[:, None]
    rbf = np.exp(-gamma * (d_arr - centers[None, :]) ** 2)

    return CrystalGraph(
        node_x=torch.tensor(node_feats, dtype=torch.float32),
        edge_src=torch.tensor(srcs, dtype=torch.long),
        edge_dst=torch.tensor(dsts, dtype=torch.long),
        edge_attr=torch.tensor(rbf, dtype=torch.float32),
        is_li_mask=torch.tensor(li_mask, dtype=torch.float32),
    )


class CGCNNConv(nn.Module):
    """Gated Crystal Graph Convolution (Xie & Grossman, PRL 2018)."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(2 * hidden_dim + edge_dim, 2 * hidden_dim)
        self.bn1 = nn.BatchNorm1d(2 * hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        z = torch.cat([h[edge_src], h[edge_dst], edge_attr], dim=-1)
        z = self.bn1(self.lin(z))
        gate, core = z.chunk(2, dim=-1)
        msg = torch.sigmoid(gate) * torch.nn.functional.softplus(core)
        agg = torch.zeros_like(h)
        agg.index_add_(0, edge_src, msg)
        # Degree normalization for stability across crystal coordination numbers
        deg = torch.zeros(h.size(0), 1, device=h.device, dtype=h.dtype)
        deg.index_add_(0, edge_src, torch.ones((edge_src.size(0), 1), device=h.device, dtype=h.dtype))
        agg = agg / deg.clamp(min=1.0)
        return torch.nn.functional.softplus(h + self.bn2(agg))


class CGCNNRegressor(nn.Module):
    """3-layer CGCNN with dual global + Li-sublattice attention pooling."""

    def __init__(self, node_dim: int = 12, edge_dim: int = 32, hidden_dim: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.SiLU())
        self.convs = nn.ModuleList([CGCNNConv(hidden_dim, edge_dim) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.embed(batch["node_x"])
        for conv in self.convs:
            h = conv(h, batch["edge_src"], batch["edge_dst"], batch["edge_attr"])
        n_graphs = int(batch["n_graphs"])
        g_idx = batch["graph_idx"]
        # Global mean pool
        g_sum = torch.zeros((n_graphs, h.size(-1)), device=h.device, dtype=h.dtype)
        g_cnt = torch.zeros((n_graphs, 1), device=h.device, dtype=h.dtype)
        g_sum.index_add_(0, g_idx, h)
        g_cnt.index_add_(0, g_idx, torch.ones((h.size(0), 1), device=h.device, dtype=h.dtype))
        g_mean = g_sum / g_cnt.clamp(min=1.0)
        # Li-weighted pool (falls back to global mean if no Li atoms in XRD CIF)
        li_w = batch["is_li_mask"].unsqueeze(-1)
        li_sum = torch.zeros_like(g_sum)
        li_cnt = torch.zeros_like(g_cnt)
        li_sum.index_add_(0, g_idx, h * li_w)
        li_cnt.index_add_(0, g_idx, li_w)
        has_li = (li_cnt > 0.5).to(h.dtype)
        li_mean = has_li * (li_sum / li_cnt.clamp(min=1.0)) + (1.0 - has_li) * g_mean
        return self.head(torch.cat([g_mean, li_mean], dim=-1)).squeeze(-1)


def collate_graphs(graphs: List[CrystalGraph], device: torch.device) -> Dict[str, torch.Tensor]:
    node_xs, srcs, dsts, eattrs, li_masks, g_idxs = [], [], [], [], [], []
    offset = 0
    for gi, g in enumerate(graphs):
        n = g.node_x.size(0)
        node_xs.append(g.node_x)
        srcs.append(g.edge_src + offset)
        dsts.append(g.edge_dst + offset)
        eattrs.append(g.edge_attr)
        li_masks.append(g.is_li_mask)
        g_idxs.append(torch.full((n,), gi, dtype=torch.long))
        offset += n
    return {
        "node_x": torch.cat(node_xs, dim=0).to(device),
        "edge_src": torch.cat(srcs, dim=0).to(device),
        "edge_dst": torch.cat(dsts, dim=0).to(device),
        "edge_attr": torch.cat(eattrs, dim=0).to(device),
        "is_li_mask": torch.cat(li_masks, dim=0).to(device),
        "graph_idx": torch.cat(g_idxs, dim=0).to(device),
        "n_graphs": len(graphs),
    }


def fit_predict_cgcnn(
    train_graphs: List[CrystalGraph],
    y_train: np.ndarray,
    test_graphs: List[CrystalGraph],
    seed: int = 42,
    epochs: int = 150,
    batch_size: int = 32,
    lr: float = 1.5e-3,
) -> np.ndarray:
    """Fit a CGCNN regressor strictly on train_graphs and return predictions on test_graphs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train)) + 1e-6
    y_norm = ((y_train - y_mean) / y_std).astype(np.float32)

    # Internal 15% validation split for early stopping strictly inside training fold
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_graphs))
    n_val = max(12, int(0.15 * len(train_graphs)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    model = CGCNNRegressor(node_dim=12, edge_dim=32, hidden_dim=48, n_layers=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    loss_fn = nn.HuberLoss(delta=1.0)

    # Pre-collate validation batch + mini-batches (batch_size=32 -> ~6-7 gradient steps/epoch)
    val_batch = collate_graphs([train_graphs[i] for i in val_idx], device)
    y_val_t = torch.tensor(y_norm[val_idx], dtype=torch.float32, device=device)

    tr_batches = []
    for start in range(0, len(tr_idx), batch_size):
        b_idx = tr_idx[start : start + batch_size]
        if len(b_idx) < 2:
            continue
        tr_batches.append(
            (
                collate_graphs([train_graphs[i] for i in b_idx], device),
                torch.tensor(y_norm[b_idx], dtype=torch.float32, device=device),
            )
        )

    best_loss = float("inf")
    best_state = None
    patience = 25
    wait = 0

    for _ in range(epochs):
        model.train()
        for bi in rng.permutation(len(tr_batches)):
            batch, yb = tr_batches[int(bi)]
            opt.zero_grad()
            pred = model(batch)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_batch), y_val_t).item())
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_batch = collate_graphs(test_graphs, device)
        preds_norm = model(te_batch).cpu().numpy()
    return preds_norm * y_std + y_mean
