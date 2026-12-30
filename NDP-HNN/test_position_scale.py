"""Tests that the model works on standardised positions, not raw coordinates."""
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np
import pytest
import torch

from data_io import load_dataset
from hyperedges import make_hyperedges_alive
from model import DynGrowingHNN
from snapshots import build_snapshots
from train import train_model

K, RADIUS = 5, 25.0


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(os.path.join(ROOT, "data", "cells_birth_and_pos.csv"))


@pytest.fixture(scope="module")
def snapshots(dataset):
    # the first 40 time steps are enough here and keep the tests fast
    return build_snapshots(dict(dataset, T_max=39), k=K, spatial_radius=RADIUS)


def test_positions_are_standardised(dataset, snapshots):
    x = snapshots[0].x

    assert torch.allclose(x[:, :3].mean(0), torch.zeros(3), atol=1e-4)
    assert torch.allclose(x[:, :3].std(0, unbiased=False), torch.ones(3), atol=1e-4)
    # the birth time is already in [0, 1]
    assert torch.equal(x[:, 3], torch.tensor(dataset["birth_feat"][:, 3]))


def test_radius_still_uses_the_original_units(dataset, snapshots):
    t = 39
    _, hyperedges, _ = make_hyperedges_alive(
        t, dataset["cells"], dataset["df"], dataset["idx"], dataset["G_lin"],
        dataset["birth_feat"], dataset["birth_times"], k=K, spatial_r=RADIUS)
    row, col = snapshots[t].edge_index

    assert [tuple(row[col == e].tolist()) for e in range(int(col.max()) + 1)] == hyperedges


def test_axis_without_spread_gives_no_nan(dataset):
    feat = dataset["birth_feat"].copy()
    feat[:, 2] = 7.0

    snaps = build_snapshots(dict(dataset, birth_feat=feat, T_max=0), k=K, spatial_radius=RADIUS)

    assert torch.isfinite(snaps[0].x).all()


@pytest.mark.parametrize("rnn_type", ["rnn", "gru", "lstm"])
def test_hidden_state_is_not_saturated(snapshots, rnn_type):
    torch.manual_seed(0)
    model = DynGrowingHNN(in_dim=4, hid_dim=64, rnn_type=rnn_type).eval()
    state = None
    with torch.no_grad():
        for data in snapshots:
            state, _, _ = model(data, state)
    h = state[0] if rnn_type == "lstm" else state

    # tanh keeps the state in [-1, 1]; values stuck at the ends carry no information
    assert (h[snapshots[-1].alive].abs() > 0.95).float().mean() < 0.05


def test_position_loss_is_in_standardised_units(dataset, snapshots):
    torch.manual_seed(0)
    model = DynGrowingHNN(in_dim=4, hid_dim=16, out_dim=16)

    _, history = train_model(model, snapshots, dataset, epochs=1, device="cpu")

    assert history["loss_xyz"][0] < 5.0
