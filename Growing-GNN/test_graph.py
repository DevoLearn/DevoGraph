"""Tests for cell division in Graph."""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import pytest
import torch

from graph import Graph

POSITION = {"A": 0.0, "B": 10.0, "C": 20.0, "Aa": 100.0, "Ap": 200.0, "Ba": 300.0, "Bp": 400.0}


def _row(label):
    return torch.full((3,), POSITION[label])


def _chain():
    """A - B - C"""
    nodes = torch.stack([_row("A"), _row("B"), _row("C")])
    return Graph(nodes, {0: [1], 1: [0, 2], 2: [1]}, {0: "A", 1: "B", 2: "C"})


def _divide(graph, parent, daughters):
    index = next(i for i, label in graph.labels.items() if label == parent)
    rows = torch.stack([_row(d) for d in daughters])
    return graph.add_daughter_cells(rows, index, list(daughters))[0]


def _edges(graph):
    return {(graph.labels[a], graph.labels[b]) for a, bs in graph.edge_dict.items() for b in bs}


def _both_ways(*pairs):
    return {p for a, b in pairs for p in ((a, b), (b, a))}


@pytest.mark.parametrize("parent, daughters", [("A", ("Aa", "Ap")), ("B", ("Ba", "Bp"))])
def test_label_index_is_the_node_row(parent, daughters):
    graph = _divide(_chain(), parent, daughters)
    assert list(graph.labels) == list(range(graph.nodes.size(0)))
    for index, label in graph.labels.items():
        assert torch.equal(graph.nodes[index], _row(label))


def test_daughters_are_linked_and_inherit_the_neighbours():
    graph = _divide(_chain(), "A", ("Aa", "Ap"))
    assert _edges(graph) == _both_ways(("Aa", "Ap"), ("Aa", "B"), ("Ap", "B"), ("B", "C"))


def test_edge_lengths_after_two_divisions():
    graph = _divide(_divide(_chain(), "A", ("Aa", "Ap")), "B", ("Ba", "Bp"))
    data = graph.to_data()
    for (a, b), length in zip(data.edge_index.t().tolist(), data.edge_attr.tolist()):
        expected = torch.dist(_row(graph.labels[a]), _row(graph.labels[b])).item()
        assert length == pytest.approx(expected)
