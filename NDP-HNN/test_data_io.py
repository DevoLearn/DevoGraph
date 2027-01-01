"""
Tests for birth times and birth features in NDP-HNN load_dataset().

Each row of cells_birth_and_pos.csv describes one division: "Birth Time" is when
the Parent Cell divides, i.e. when Daughter 1 and Daughter 2 are born.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from data_io import load_dataset
from snapshots import build_snapshots

BUNDLED_CSV = os.path.join(os.path.dirname(__file__), 'data', 'cells_birth_and_pos.csv')

# P0 divides at 0, AB at 17, P1 at 18, ABa at 35
DIVISIONS = [
    ('P0',  [0., 0., 0.], 'AB',  'P1',  0),
    ('AB',  [1., 0., 0.], 'ABa', 'ABp', 17),
    ('P1',  [2., 0., 0.], 'EMS', 'P2',  18),
    ('ABa', [3., 0., 0.], 'ABal', 'ABar', 35),
]
BIRTHS = {'P0': 0, 'AB': 0, 'P1': 0, 'ABa': 17, 'ABp': 17,
          'EMS': 18, 'P2': 18, 'ABal': 35, 'ABar': 35}


def load(tmp_path, rows):
    path = tmp_path / 'cells.csv'
    pd.DataFrame([
        {'Parent Cell': p, 'parent_x': xyz[0], 'parent_y': xyz[1], 'parent_z': xyz[2],
         'Daughter 1': d1, 'Daughter 2': d2, 'Birth Time': t}
        for p, xyz, d1, d2, t in rows
    ]).to_csv(path, index=False)
    return load_dataset(str(path))


# The bundled csv is not sorted by time, so the result must not depend on row order.
@pytest.mark.parametrize('rows', [DIVISIONS, DIVISIONS[::-1]], ids=['sorted', 'reversed'])
def test_cell_is_born_when_its_mother_divides(tmp_path, rows):
    ds = load(tmp_path, rows)

    assert ds['birth_times'] == BIRTHS
    for cell, t in BIRTHS.items():
        assert ds['birth_feat'][ds['idx'][cell], 3] == pytest.approx(t / 35)


@pytest.mark.parametrize('rows', [DIVISIONS, DIVISIONS[::-1]], ids=['sorted', 'reversed'])
def test_dividing_cell_keeps_its_own_position(tmp_path, rows):
    ds = load(tmp_path, rows)

    def pos(cell):
        return ds['birth_feat'][ds['idx'][cell], :3].tolist()

    for cell, xyz, *_ in DIVISIONS:
        assert pos(cell) == xyz
    # ABal never divides, so it has no row of its own and inherits ABa's position
    assert pos('ABal') == [3., 0., 0.]


def test_snapshots_contain_cells_from_birth(tmp_path):
    ds = load(tmp_path, DIVISIONS)
    snapshots = build_snapshots(ds, k=5, spatial_radius=25.0)

    def cells_in_hyperedges(t):
        return {ds['cells'][i] for i in snapshots[t].edge_index[0].tolist()}

    assert cells_in_hyperedges(0) == {'P0', 'AB', 'P1'}
    assert cells_in_hyperedges(17) == {'P0', 'AB', 'P1', 'ABa', 'ABp'}


def test_bundled_csv_founder_birth_times():
    birth_times = load_dataset(BUNDLED_CSV)['birth_times']

    assert birth_times['AB'] == birth_times['P1'] == 0
    assert birth_times['ABa'] == birth_times['ABp'] == 17
    assert birth_times['EMS'] == birth_times['P2'] == 18


def test_bundled_csv_cells_sharing_a_name_are_separate():
    ds = load_dataset(BUNDLED_CSV)
    G = ds['G_lin']

    assert nx.is_forest(G)
    assert max(d for _, d in G.in_degree()) == 1

    # the germline P1 keeps its name, the later one from the AB lineage does not
    assert list(G.predecessors('P1')) == ['P0']
    assert ds['birth_times']['P1 (ABplapaap d2)'] == 225
    # both daughters of Caaaa are hyp7 cells
    assert set(G.successors('Caaaa')) == {'hyp7 (Caaaa d1)', 'hyp7 (Caaaa d2)'}


def test_bundled_csv_lists_each_division_once():
    df = pd.read_csv(BUNDLED_CSV)
    repeated = df.loc[df['Parent Cell'].duplicated(), 'Parent Cell'].tolist()

    assert repeated == []


@pytest.mark.parametrize('cell', ['MSaaaaaa', 'MSaaaaap', 'MSaaaapp'])
def test_cells_that_were_listed_twice_have_a_position(cell):
    ds = load_dataset(BUNDLED_CSV)

    assert ds['birth_feat'][ds['idx'][cell], :3].all()
