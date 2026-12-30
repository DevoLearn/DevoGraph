"""
Tests that neurons keep all their synapses when two of them are connected by
both a chemical and an electrical synapse.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import pytest

from devotg.analysis.network_analysis import ConnectomeNetworkAnalyzer
from devotg.data.connectome_loader import ConnectomeDatasetLoader

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'connectome_datasets')


@pytest.fixture(scope='module')
def connectome(tmp_path_factory):
    out = tmp_path_factory.mktemp('processed')
    loader = ConnectomeDatasetLoader(DATA_DIR)
    loader.load_datasets()
    loader.create_dtdg_dataset()
    loader.save_dtdg_dataset(str(out))
    return pd.read_csv(out / 'dtdg_edges_temporal.csv'), pd.read_csv(out / 'dtdg_nodes.csv')


def test_both_connection_types_are_counted():
    edges = pd.DataFrame({
        'timepoint': [1, 1, 1],
        'source_name': ['A', 'A', 'B'],
        'target_name': ['B', 'B', 'C'],
        'type': ['chemical', 'electrical', 'chemical'],
        'weight': [5, 2, 1],
    })
    nodes = pd.DataFrame({'node_id': [0, 1, 2], 'node_name': ['A', 'B', 'C'], 'node_type': ['inter'] * 3})
    metrics = ConnectomeNetworkAnalyzer(edges, nodes).calculate_network_metrics(1)
    assert metrics['weighted_out_degree'] == {'A': 7, 'B': 1, 'C': 0}
    assert metrics['weighted_in_degree'] == {'A': 0, 'B': 7, 'C': 1}


def test_weighted_degrees_match_the_datasets(connectome):
    edges, nodes = connectome
    analyzer = ConnectomeNetworkAnalyzer(edges, nodes)
    for timepoint, current in edges.groupby('timepoint'):
        metrics = analyzer.calculate_network_metrics(timepoint)
        assert sum(metrics['weighted_in_degree'].values()) == current['weight'].sum()
        assert sum(metrics['weighted_out_degree'].values()) == current['weight'].sum()
