"""
Tests that a cell keeps the generation of its first birth when the same name is
used again later. In the C. elegans data, P1-P4 are born from P0-P3, and the
names appear again in the AB lineage.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use('Agg')
import pandas as pd
import pytest

from devotg.analysis.statistics import lineage_analysis
from devotg.data.temporal_graph_builder import TemporalGraphBuilder
from devotg.visualization.cell_visualizer import CellDivisionVisualizer

CSV_PATH = os.path.join(
    os.path.dirname(__file__), 'data', 'cell_lineage_datasets', 'cells_birth_and_pos.csv')
EXPECTED = {'P0': 0, 'AB': 1, 'P1': 1, 'EMS': 2, 'P2': 2, 'C': 3, 'P3': 3, 'D': 4, 'P4': 4}


@pytest.fixture(scope='module')
def df():
    return pd.read_csv(CSV_PATH)


def test_temporal_graph_generations():
    builder = TemporalGraphBuilder()
    generation = builder.build_from_csv(CSV_PATH).generation
    ids = builder.get_node_mapping(CSV_PATH)
    assert {cell: int(generation[ids[cell]]) for cell in EXPECTED} == EXPECTED


def test_visualizer_generations(df):
    generation_map = CellDivisionVisualizer(df.copy()).generation_map
    assert {cell: generation_map[cell] for cell in EXPECTED} == EXPECTED


def test_lineage_depth_does_not_go_through_a_reused_name():
    # P1 divides at t=10. The P1 born at t=30 is another cell and has no division.
    df = pd.DataFrame({
        'Parent Cell': ['P0', 'P1', 'AB', 'ABa'],
        'Daughter 1': ['AB', 'EMS', 'ABa', 'G2'],
        'Daughter 2': ['P1', 'P2', 'ABp', 'P1'],
        'Birth Time': [0, 10, 12, 30],
    })
    assert lineage_analysis(df)['generation_analysis']['max_generation_depth'] == 3


def test_lineage_depth_of_the_dataset(df):
    depth = lineage_analysis(df)['generation_analysis']['max_generation_depth']
    generation_map = CellDivisionVisualizer(df.copy()).generation_map
    assert depth == max(generation_map.values())
