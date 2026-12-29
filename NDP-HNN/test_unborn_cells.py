"""Tests that a cell takes part in the model only from its birth on."""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import pytest
import torch
from torch_geometric.data import Data

from losses import incidence_bce
from model import DynGrowingHNN, DynHNN

N, HID = 4, 16
X = torch.tensor([[0., 0., 0., 0.], [1., 0., 0., 0.], [0., 1., 0., .5], [1., 1., 0., .5]])
# one spatial hyperedge joining the two cells that are alive from the start
EDGES = torch.tensor([[0, 1], [0, 0]])


def snapshot(alive):
    return Data(x=X, edge_index=EDGES, edge_attr=torch.zeros(2, dtype=torch.long),
                alive=torch.tensor(alive))


BEFORE = snapshot([True, True, False, False])
AFTER = snapshot([True, True, True, True])


def run(model, snapshots):
    model.eval()
    state = None
    with torch.no_grad():
        for data in snapshots:
            state, _, _ = model(data, state)
    return state


def make(rnn_type, use_transformer=False):
    torch.manual_seed(0)
    if rnn_type == "simple":
        return DynHNN(in_dim=4, hid_dim=HID)
    return DynGrowingHNN(in_dim=4, hid_dim=HID, rnn_type=rnn_type, use_transformer=use_transformer)


@pytest.mark.parametrize("rnn_type", ["rnn", "gru", "lstm"])
@pytest.mark.parametrize("use_transformer", [False, True])
def test_time_before_birth_does_not_change_a_newborn_cell(rnn_type, use_transformer):
    model = make(rnn_type, use_transformer)

    early = run(model, [BEFORE, AFTER])
    late = run(model, [BEFORE] * 50 + [AFTER])

    for a, b in zip(early if rnn_type == "lstm" else [early], late if rnn_type == "lstm" else [late]):
        # cells 2 and 3 are born in the last snapshot of both runs
        assert torch.allclose(a[2:], b[2:], atol=1e-6)
        # cells 0 and 1 have lived longer in the second run
        assert not torch.allclose(a[:2], b[:2], atol=1e-6)


@pytest.mark.parametrize("rnn_type", ["simple", "rnn", "gru", "lstm"])
def test_unborn_cells_have_no_state(rnn_type):
    state = run(make(rnn_type), [BEFORE, BEFORE])

    for s in state if rnn_type == "lstm" else [state]:
        assert (s[2:] == 0).all()
        assert (s[:2] != 0).any()


def test_incidence_loss_ignores_unborn_cells():
    emb = torch.randn(N, HID, generator=torch.Generator().manual_seed(0), requires_grad=True)
    changed = emb.detach().clone()
    changed[2:] += 10.0

    loss = incidence_bce(emb, BEFORE)
    loss.backward()

    assert torch.isclose(loss, incidence_bce(changed, BEFORE))
    assert (emb.grad[2:] == 0).all()
    assert (emb.grad[:2] != 0).any()
