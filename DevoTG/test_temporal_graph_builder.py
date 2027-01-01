"""
Tests for the event order in build_cell_ctdg().

The TGN reads events in list order and train_val_test_split() cuts the list by
position, so events have to be sorted by time. The bundled csv is not.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import pytest

from devotg.data.temporal_graph_builder import TemporalGraphBuilder, build_cell_ctdg

BUNDLED_CSV = os.path.join(
    os.path.dirname(__file__), 'data', 'cell_lineage_datasets', 'cells_birth_and_pos.csv')


@pytest.fixture(scope='module')
def events():
    return build_cell_ctdg(BUNDLED_CSV)


def test_events_are_in_time_order(events):
    backward = int((events.t[1:] < events.t[:-1]).sum())
    assert backward == 0, f"{backward} events are earlier than the event before them"


def test_split_does_not_train_on_the_future(events):
    train, val, test = events.train_val_test_split(val_ratio=0.15, test_ratio=0.15)

    last_train, first_val = int(train.t.max()), int(val.t.min())
    last_val, first_test = int(val.t.max()), int(test.t.min())

    assert last_train < first_val
    assert last_val < first_test


def test_node_ids_match_get_node_mapping(events):
    """get_node_mapping() numbers cells in file order, so sorting must not renumber them."""
    ids = TemporalGraphBuilder().get_node_mapping(BUNDLED_CSV)
    df = pd.read_csv(BUNDLED_CSV)
    expected = sorted(
        (ids[row['Parent Cell']], ids[row[daughter]], row['Birth Time'])
        for _, row in df.iterrows() for daughter in ('Daughter 1', 'Daughter 2'))

    assert sorted(zip(events.src.tolist(), events.dst.tolist(), events.t.tolist())) == expected


def test_bundled_csv_lists_each_division_once():
    df = pd.read_csv(BUNDLED_CSV)
    repeated = df.loc[df['Parent Cell'].duplicated(), 'Parent Cell'].tolist()

    assert repeated == []
