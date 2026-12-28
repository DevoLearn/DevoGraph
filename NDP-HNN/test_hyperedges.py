"""Tests for spatial hyperedges in make_hyperedges_alive()."""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import networkx as nx

from hyperedges import make_hyperedges_alive


def _two_clusters():
    cells = ['A', 'B', 'C', 'D']
    idx = {c: i for i, c in enumerate(cells)}
    birth_feat = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [100.0, 0.0, 0.0, 0.0],
        [101.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    birth_times = {c: 0 for c in cells}
    G_lin = nx.DiGraph()
    G_lin.add_nodes_from(cells)
    return cells, idx, birth_feat, birth_times, G_lin


def _spatial(spatial_r, k=3):
    cells, idx, birth_feat, birth_times, G_lin = _two_clusters()
    _, hyperedges, he2type = make_hyperedges_alive(
        0, cells, None, idx, G_lin, birth_feat, birth_times,
        k=k, spatial_r=spatial_r,
    )
    return {he for he in hyperedges if he2type[he] == 'spatial'}


def test_small_radius_keeps_only_close_neighbours():
    assert _spatial(spatial_r=5.0) == {(0, 1), (2, 3)}


def test_large_radius_keeps_all_knn_neighbours():
    assert _spatial(spatial_r=1000.0) == {(0, 1, 2, 3)}


def test_radius_changes_the_hypergraph():
    assert _spatial(spatial_r=5.0) != _spatial(spatial_r=1000.0)


def test_radius_too_small_for_any_pair_gives_no_spatial_hyperedges():
    assert _spatial(spatial_r=0.5) == set()
