"""
Tests for the average degree and the growth rates in the network growth analysis.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use('Agg')
import pandas as pd
import pytest

from devotg.analysis.network_analysis import ConnectomeNetworkAnalyzer
from devotg.visualization.connectome_visualizer import ConnectomeVisualizer


def _make_data(targets_per_timepoint):
    """A connects to each of the listed targets, with one synapse per connection."""
    edges = pd.DataFrame([
        {'timepoint': tp, 'time_hours': tp * 5, 'stage': 'L1', 'source_name': 'A',
         'target_name': target, 'type': 'chemical', 'weight': 1}
        for tp, targets in enumerate(targets_per_timepoint, start=1) for target in targets
    ])
    nodes = pd.DataFrame({'node_id': range(6), 'node_name': list('ABCDEF'), 'node_type': ['inter'] * 6})
    return edges, nodes


def test_average_degree_counts_every_connected_node():
    # 3 edges between 4 nodes. F has no connections and is left out.
    edges, nodes = _make_data(['BCD'])
    growth = ConnectomeNetworkAnalyzer(edges, nodes).analyze_network_growth()
    assert growth['avg_in_degree'].tolist() == [0.75]
    assert growth['avg_out_degree'].tolist() == [0.75]


def test_plot_uses_the_same_average_degree():
    edges, nodes = _make_data(['B', 'BCD'])
    growth = ConnectomeNetworkAnalyzer(edges, nodes).analyze_network_growth()
    plotted = ConnectomeVisualizer(edges, nodes, pd.DataFrame())._calculate_growth_metrics()
    for column in ('avg_in_degree', 'avg_out_degree'):
        assert plotted[column].tolist() == growth[column].tolist()


def test_growth_rate_is_the_change_per_step():
    # 1, 3 and 5 edges: 2 more edges in each of the 2 steps
    edges, nodes = _make_data(['B', 'BCD', 'BCDEF'])
    summary = ConnectomeNetworkAnalyzer(edges, nodes).generate_comprehensive_network_report()['summary_statistics']
    assert summary['growth_rate_edges'] == pytest.approx(2)
    assert summary['growth_rate_synapses'] == pytest.approx(2)
