"""Tests for the optional transformer encoder in DynGrowingHNN."""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import torch
from torch_geometric.data import Data

from model import DynGrowingHNN

N, IN_DIM, HID = 5, 4, 16


def _model():
    torch.manual_seed(0)
    model = DynGrowingHNN(in_dim=IN_DIM, hid_dim=HID, out_dim=HID,
                          conv_type="hsage", rnn_type="gru",
                          use_transformer=True)
    return model.eval()


def _data(x, alive):
    return Data(
        x=x,
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_attr=torch.empty((0,), dtype=torch.long),
        t=torch.zeros(N, dtype=torch.long),
        alive=alive,
    )


def _state(model, x, alive):
    with torch.no_grad():
        state, _, _ = model(_data(x, alive))
    return state


def test_transformer_mixes_information_across_alive_cells():
    model = _model()
    alive = torch.ones(N, dtype=torch.bool)
    x = torch.randn(N, IN_DIM)
    x2 = x.clone()
    x2[4] += 10.0

    h, h2 = _state(model, x, alive), _state(model, x2, alive)

    assert not torch.allclose(h[0], h2[0])


def test_unborn_cells_do_not_affect_alive_cells():
    model = _model()
    alive = torch.tensor([True, True, True, False, False])
    x = torch.randn(N, IN_DIM)
    x2 = x.clone()
    x2[4] += 10.0

    h, h2 = _state(model, x, alive), _state(model, x2, alive)

    assert torch.allclose(h[:3], h2[:3], atol=1e-6)


def test_runs_without_alive_attribute():
    model = _model()
    data = _data(torch.randn(N, IN_DIM), alive=None)
    del data.alive
    with torch.no_grad():
        state, pred_xyz, _ = model(data)
    assert state.shape == (N, HID)
    assert pred_xyz.shape == (N, 3)
