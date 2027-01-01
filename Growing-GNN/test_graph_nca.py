"""Tests for training GraphNCA on a cell division."""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import pytest
import torch

pytest.importorskip("cma")

from graph import Graph
from graph_nca import GraphNCA

CSV = os.path.join(os.path.dirname(__file__), "cells_birth_and_pos.csv")


@pytest.fixture
def division():
    """The first division in the notebook: P1 -> EMS + P2, next to AB."""
    torch.manual_seed(0)
    graph = Graph(torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), {0: [1]}, {0: "P1", 1: "AB"})
    return GraphNCA(graph, CSV, 3), graph, 0, ["EMS", "P2"]


def _params(nca, scale):
    size = sum(p.numel() for p in nca.parameters())
    return (scale * torch.randn(size)).numpy()


def _distance_error(nca, graph):
    """Mean squared distance error of a graph, computed without GraphNCA."""
    true = torch.stack([nca.true_positions[label] for label in graph.labels.values()])
    return (torch.cdist(graph.nodes, graph.nodes) - torch.cdist(true, true)).pow(2).mean().item()


def test_loss_depends_on_the_parameters(division):
    nca, graph, parent, daughters = division
    nca.set_division(graph, parent, daughters)
    losses = []
    for scale in (0.1, 0.5, 1.0):
        nca.objective_function(_params(nca, scale))
        losses.append(torch.nn.functional.mse_loss(nca.predicted_distance_matrix, nca.true_distance_matrix).item())
    assert len(set(losses)) == 3


@pytest.mark.parametrize("parent, daughters", [(0, ["EMS", "P2"]), (1, ["ABa", "ABp"])])
def test_loss_is_the_error_of_the_grown_graph(division, parent, daughters):
    nca, graph, _, _ = division
    nca.set_division(graph, parent, daughters)
    loss = nca.objective_function(_params(nca, 0.5))
    penalty = 1e-5 * sum(p.pow(2).sum() for p in nca.parameters()).item()

    grown, _ = nca.grow(graph, parent, daughters)
    assert loss - penalty == pytest.approx(_distance_error(nca, grown), rel=1e-4)


def test_training_places_the_daughters_better(division):
    nca, graph, parent, daughters = division
    before, _ = nca.grow(graph, parent, daughters)
    nca.optimize_with_cma_es(graph, parent, daughters, max_iterations=50)
    after, _ = nca.grow(graph, parent, daughters)
    assert _distance_error(nca, after) < 0.1 * _distance_error(nca, before)


def test_weights_stay_small_over_several_divisions(division):
    nca, graph, _, _ = division
    for parent, daughters in [("P1", ["EMS", "P2"]), ("AB", ["ABa", "ABp"]), ("ABa", ["ABal", "ABar"])]:
        index = next(i for i, label in graph.labels.items() if label == parent)
        nca.optimize_with_cma_es(graph, index, daughters)
        graph, _ = nca.grow(graph, index, daughters)

    weights = torch.cat([p.flatten() for p in nca.parameters()])
    assert weights.pow(2).mean().sqrt() < 1.0


def test_training_does_not_change_the_graph(division):
    nca, graph, parent, daughters = division
    nodes = graph.nodes.clone()
    nca.optimize_with_cma_es(graph, parent, daughters, max_iterations=2)
    assert torch.equal(graph.nodes, nodes)
    assert graph.labels == {0: "P1", 1: "AB"}
    assert graph.edge_dict == {0: [1]}
