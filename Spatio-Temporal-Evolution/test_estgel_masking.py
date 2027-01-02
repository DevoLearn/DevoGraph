"""Regression tests for growing-node masking in ESTGELTimestepBlock and
signed-degree normalization in DynamicNodeLearning._gcn().
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch_geometric.data import Data

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.estgel_layers import DynamicNodeLearning, ESTGELTimestepBlock


def _make_partial_alive_embryo(N: int = 20, n_alive: int = 8, d: int = 5, T: int = 2) -> Data:
    torch.manual_seed(0)
    x = torch.randn(N, d, T)
    alive_mask = torch.zeros(N, T, dtype=torch.bool)
    alive_mask[:n_alive, :] = True

    # Edges only between alive cells at t=0 and t=1
    src = torch.arange(n_alive - 1).repeat(T)
    dst = (torch.arange(n_alive - 1) + 1).repeat(T)
    edge_t = torch.arange(T).repeat_interleave(n_alive - 1)
    return Data(
        x=x,
        alive_mask=alive_mask,
        edge_index=torch.stack([src, dst]),
        edge_t=edge_t,
        T=T,
    )


class TestESTGELMaskingAndGCNNorm(unittest.TestCase):
    def test_inactive_cells_have_zero_A_hat_and_X_hat(self):
        data = _make_partial_alive_embryo(N=20, n_alive=8, d=5, T=2)
        block = ESTGELTimestepBlock(K=3, in_dim=5, max_nodes=20, Lz=4, Lr=4, Lh=4)
        block.eval()

        # Run two timesteps so A_hat_prev is non-zero (triggers bilinear row+col leakage if unmasked).
        with torch.no_grad():
            out0 = block.forward_timestep(data, t_idx=0)
            out1 = block.forward_timestep(data, t_idx=1, A_hat_prev=out0.A_hat, X_hat_prev=out0.X_hat)

        alive = data.alive_mask[:, 1]
        dead = ~alive

        # Dead rows and columns in A_hat must be strictly zero.
        self.assertEqual(out1.A_hat[dead, :].abs().max().item(), 0.0)
        self.assertEqual(out1.A_hat[:, dead].abs().max().item(), 0.0)
        # Dead node embeddings must be strictly zero.
        self.assertEqual(out1.X_hat[dead, :].abs().max().item(), 0.0)
        # Alive nodes still have non-zero outputs.
        self.assertGreater(out1.A_hat[alive][:, alive].abs().sum().item(), 0.0)
        self.assertGreater(out1.X_hat[alive, :].abs().sum().item(), 0.0)

    def test_large_drl_weights_do_not_leak_to_dead_cells(self):
        data = _make_partial_alive_embryo(N=20, n_alive=6, d=5, T=2)
        block = ESTGELTimestepBlock(K=3, in_dim=5, max_nodes=20, Lz=4, Lr=4, Lh=4)
        with torch.no_grad():
            block.drl.ZE_params.mul_(50.0)
            block.drl.RE_params.mul_(50.0)
            block.drl.HE_params.mul_(50.0)
            out0 = block.forward_timestep(data, t_idx=0)
            out1 = block.forward_timestep(data, t_idx=1, A_hat_prev=out0.A_hat, X_hat_prev=out0.X_hat)

        dead = ~data.alive_mask[:, 1]
        self.assertEqual(out1.A_hat[dead, :].abs().max().item(), 0.0)
        self.assertEqual(out1.A_hat[:, dead].abs().max().item(), 0.0)
        self.assertEqual(out1.X_hat[dead, :].abs().max().item(), 0.0)

    def test_gcn_norm_is_bounded_for_signed_adjacency(self):
        torch.manual_seed(42)
        dnl = DynamicNodeLearning(in_dim=4, hidden_dim=8)
        with torch.no_grad():
            dnl.W_gcn.weight.copy_(torch.eye(8, 4))

        # Row 0 has a large negative signed sum (-100) with large magnitude entries.
        A_signed = torch.tensor([
            [-100.0, 0.0, 0.0],
            [50.0, -50.0, 0.0],
            [0.0, 2.0, 2.0],
        ])
        X = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ])

        # With L1 degree normalization:
        #   row 0: |-100|/100 = 1.0 -> -1.0 -> ReLU -> 0.0
        #   row 1: (50 - 50)/100 = 0.0 -> ReLU -> 0.0
        #   row 2: (2 + 2)/4 = 1.0 -> ReLU -> 1.0
        h = dnl._gcn(A_signed, X)
        self.assertTrue(torch.isfinite(h).all())
        self.assertLessEqual(h.abs().max().item(), 1.0 + 1e-6)
        self.assertAlmostEqual(h[2, 0].item(), 1.0, places=5)

    def test_gcn_norm_matches_unsigned_degree_for_nonnegative_adjacency(self):
        torch.manual_seed(0)
        dnl = DynamicNodeLearning(in_dim=3, hidden_dim=4)
        A_pos = torch.tensor([
            [0.0, 2.0, 6.0],
            [1.0, 0.0, 3.0],
            [0.0, 0.0, 0.0],
        ])
        X = torch.randn(3, 3)

        expected = torch.relu((A_pos / A_pos.sum(dim=1, keepdim=True).clamp(min=1.0)) @ dnl.W_gcn(X))
        actual = dnl._gcn(A_pos, X)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_gradients_flow_to_alive_nodes_and_not_dead_inputs(self):
        data = _make_partial_alive_embryo(N=16, n_alive=6, d=5, T=2)
        data.x.requires_grad_(True)
        block = ESTGELTimestepBlock(K=3, in_dim=5, max_nodes=16, Lz=4, Lr=4, Lh=4)
        out = block.forward_timestep(data, t_idx=0)
        out.X_hat.sum().backward()

        dead = ~data.alive_mask[:, 0]
        alive = data.alive_mask[:, 0]
        self.assertEqual(data.x.grad[dead, :, 0].abs().max().item(), 0.0)
        self.assertGreater(data.x.grad[alive, :, 0].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
