"""Tests for ConnectomeNetworkAnalyzer.detect_network_communities()."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import pytest

from devotg.analysis.network_analysis import ConnectomeNetworkAnalyzer


@pytest.fixture
def analyzer():
    # two triangles joined by one edge
    pairs = [('a', 'b'), ('b', 'c'), ('a', 'c'),
             ('d', 'e'), ('e', 'f'), ('d', 'f'), ('c', 'd')]
    edges = pd.DataFrame(pairs, columns=['source_name', 'target_name'])
    edges['weight'] = 1
    edges['timepoint'] = 1
    nodes = pd.DataFrame({'name': list('abcdef'), 'timepoint': 1})
    return ConnectomeNetworkAnalyzer(edges, nodes)


@pytest.mark.parametrize('kwargs', [{}, {'method': 'louvain'}])
def test_louvain_finds_both_triangles(analyzer, kwargs):
    result = analyzer.detect_network_communities(1, **kwargs)
    assert result['num_communities'] == 2
    assert sorted(sorted(c) for c in result['communities']) == [list('abc'), list('def')]


def test_unknown_method_raises(analyzer):
    with pytest.raises(ValueError):
        analyzer.detect_network_communities(1, method='leiden')
