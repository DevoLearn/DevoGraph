"""HNNs C Elegans Embryogenesis

Contributer: Lalith Bharadwaj Baru
"""
from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
from scipy.sparse import coo_matrix
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix
from hyperedges import make_hyperedges_alive

def standardise_positions(birth_feat: np.ndarray) -> np.ndarray:
    """
    Return a copy of birth_feat with x, y and z at mean 0 and std 1.

    Raw coordinates are in the hundreds, which pushes the recurrent state to
    the ends of tanh, where all cells look the same.
    """
    feat = birth_feat.copy()
    std = feat[:, :3].std(axis=0)
    std[std == 0] = 1.0
    feat[:, :3] = (feat[:, :3] - feat[:, :3].mean(axis=0)) / std
    return feat

def build_snapshots(dataset: Dict[str, Any],
                    k: int,
                    spatial_radius: float) -> List[Data]:
    df = dataset['df']; cells = dataset['cells']
    idx = dataset['idx']; T_max = dataset['T_max']
    birth_feat = dataset['birth_feat']; G_lin = dataset['G_lin']
    birth_times = dataset['birth_times']
    #--- model input; the hyperedges below keep the original units for spatial_radius
    node_feat = standardise_positions(birth_feat)

    snapshots = []
    for t in range(int(T_max) + 1):
        alive_idx, H, he2type = make_hyperedges_alive(
            t, cells, df, idx, G_lin, birth_feat, birth_times,
            k=k, spatial_r=spatial_radius
        )
        #--- incidence -> bipartite edge_index
        rows, cols = [], []
        for e_id, nodes in enumerate(H):
            rows.extend(nodes)
            cols.extend([e_id] * len(nodes))
        if len(rows) == 0:
            Hmat = coo_matrix((0,0))
            edge_index = torch.empty((2,0), dtype=torch.long)
            e_types = torch.empty((0,), dtype=torch.long)
        else:
            Hmat = coo_matrix((np.ones(len(rows)), (rows, cols)),
                              shape=(len(cells), len(H)))
            edge_index, _ = from_scipy_sparse_matrix(Hmat)
            #--- [0=spatial, 1=lineage] — one entry per membership (per edge_index column)
            he_type_list = [
                0 if he2type[tuple(sorted(H[e]))] == 'spatial' else 1
                for e in range(len(H))
            ]
            e_types = torch.tensor(
                [he_type_list[c] for c in cols],
                dtype=torch.long
            )

        alive = torch.zeros(len(cells), dtype=torch.bool)
        alive[alive_idx] = True

        data = Data(
            x=torch.tensor(node_feat, dtype=torch.float32),
            edge_index=edge_index,
            edge_attr=e_types,
            t=torch.tensor([t] * len(cells), dtype=torch.long),
            alive=alive,
        )
        snapshots.append(data)
    return snapshots
