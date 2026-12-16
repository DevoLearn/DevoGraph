"""
Tests that the DHGNN pipeline uses one embryo at a time.

ce_temporal_data.csv holds 14 embryos one after another, without an embryo
column. Mixing them puts a mother cell and her daughters in the same frame and
computes velocities between two different embryos.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import pytest

from dhgnn_lib.cell_universe import CellUniverse
from dhgnn_lib.hyperedges import build_spatial_lookup_table
from dhgnn_lib.node_features import NodeFeatureBuilder
from dhgnn_lib.temporal_data import add_embryo_ids, load_temporal_data

RAW_DIR = os.path.join(ROOT, 'raw_dataset')


def track(cell, times, x):
    mother = 'P0' if cell == 'AB' else cell[:-1]
    return [{'cell': cell, 'time': t, 'x': x + t, 'y': 0., 'z': 0., 'size': 50, 'mother': mother}
            for t in times]


@pytest.fixture
def two_embryos(tmp_path):
    """AB divides at t=3 in the first embryo, but is still there at t=3 in the second."""
    rows = (
        track('AB', [1, 2], 0.) + track('ABa', [3, 4], 0.) + track('ABp', [3, 4], 5.)
        + track('AB', [1, 2, 3], 10.) + track('ABa', [4], 10.) + track('ABp', [4], 15.)
    )
    pd.DataFrame(rows).to_csv(tmp_path / 'ce_temporal_data.csv', index=False)
    return str(tmp_path)


def test_embryo_ids(two_embryos):
    df = add_embryo_ids(pd.read_csv(os.path.join(two_embryos, 'ce_temporal_data.csv')))

    assert df['embryo'].tolist() == [0] * 6 + [1] * 5


def test_embryo_ids_when_recording_starts_after_first_division():
    """The first embryo never shows AB, so AB is a new name when the second one starts."""
    rows = (
        track('ABa', [1, 2], 0.) + track('ABp', [1, 2], 5.)
        + track('AB', [1], 10.) + track('ABa', [2], 10.) + track('ABp', [2], 15.)
    )

    assert add_embryo_ids(pd.DataFrame(rows))['embryo'].tolist() == [0] * 4 + [1] * 3


def test_unknown_embryo_raises(two_embryos):
    with pytest.raises(ValueError, match='embryo 2'):
        load_temporal_data(two_embryos, embryo=2)


# three cells are too few for the boundary-distance feature, so its std is empty
@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_node_features_use_one_embryo(two_embryos):
    universe = CellUniverse(['AB', 'ABa', 'ABp'])

    first = NodeFeatureBuilder(two_embryos, universe)
    assert first.build(3)[:, 5].tolist() == [0., 1., 1.]    # AB has already divided
    assert max(np.abs(v).max() for v in first._raw_vel.values()) == 1.  # cells move 1 per frame

    second = NodeFeatureBuilder(two_embryos, universe, embryo=1)
    assert second.build(3)[:, 5].tolist() == [1., 0., 0.]


def test_spatial_hyperedges_use_one_embryo(two_embryos):
    table = build_spatial_lookup_table(two_embryos, min_samples=2)

    assert table.set_index('t')['members'].to_dict() == {3: 'ABa|ABp', 4: 'ABa|ABp'}


def test_bundled_csv_splits_into_14_embryos():
    df = add_embryo_ids(pd.read_csv(os.path.join(RAW_DIR, 'ce_temporal_data.csv')))

    assert df['embryo'].nunique() == 14
    assert not df.duplicated(['embryo', 'time', 'cell']).any()
    for _, frame in df.groupby(['embryo', 'time']):
        # a mother is gone once her daughters exist
        assert not frame['mother'].isin(frame['cell']).any()
