"""Regression tests for ESTGELClassifier timestep selection and forward pass."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch_geometric.data import Data

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.estgel_layers import ESTGELClassifier, select_timesteps


def _make_embryo(N: int = 12, d: int = 5, T: int = 220, seed: int = 0) -> Data:
    torch.manual_seed(seed)
    x = torch.randn(N, d, T)
    alive_mask = torch.ones(N, T, dtype=torch.bool)
    src = torch.arange(N - 1).repeat(T)
    dst = (torch.arange(N - 1) + 1).repeat(T)
    edge_t = torch.arange(T).repeat_interleave(N - 1)
    return Data(
        x=x,
        alive_mask=alive_mask,
        edge_index=torch.stack([src, dst]),
        edge_t=edge_t,
        T=T,
    )


def _make_model(N: int = 12, d: int = 5, **kwargs) -> ESTGELClassifier:
    defaults = dict(
        num_classes=2,
        K=3,
        in_dim=d,
        max_timesteps=6,
        time_stride=25,
        window_size=20,
        bptt_truncation=4,
        max_nodes=N,
        Lz=2,
        Lr=2,
        Lh=2,
    )
    defaults.update(kwargs)
    return ESTGELClassifier(**defaults)


class TestESTGELClassifierTimesteps(unittest.TestCase):
    def test_default_selected_timesteps_are_all_collected(self):
        data = _make_embryo(T=220)
        model = _make_model(max_timesteps=6, time_stride=25, window_size=20)
        model.eval()

        expected_ts = select_timesteps(
            data.alive_mask,
            max_steps=model.max_timesteps,
            stride=model.time_stride,
        )
        self.assertGreater(max(expected_ts), model.window_size)

        with torch.no_grad():
            logits, collected = model(data)

        self.assertEqual(logits.shape, (2,))
        self.assertEqual(len(collected), len(expected_ts))

    def test_explicit_timesteps_beyond_window_size_are_respected(self):
        data = _make_embryo(T=220)
        model = _make_model(window_size=20)
        model.eval()

        explicit = [0, 50, 100, 150]
        calls = 0
        orig = model.block.forward_timestep

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        model.block.forward_timestep = counted
        with torch.no_grad():
            _, collected = model(data, timesteps=explicit)

        self.assertEqual(len(collected), len(explicit))
        self.assertEqual(calls, len(explicit))

    def test_readout_uses_late_timesteps(self):
        data = _make_embryo(T=220)
        model = _make_model(max_timesteps=6, time_stride=25, window_size=20)
        model.eval()

        with torch.no_grad():
            _, collected = model(data)
            readout = model._graph_readout(
                collected,
                select_timesteps(data.alive_mask, max_steps=6, stride=25),
                data,
                torch.device("cpu"),
            )

        # Every slot (including the last, t >= 200) should be non-zero.
        chunks = readout.view(model.max_timesteps, model.max_nodes)
        for i in range(model.max_timesteps):
            self.assertGreater(chunks[i].abs().sum().item(), 0.0)

    def test_changing_late_frames_changes_logits(self):
        data_a = _make_embryo(T=220, seed=1)
        data_b = data_a.clone()
        data_b.x[:, :, 100:] = -data_b.x[:, :, 100:]

        model = _make_model(max_timesteps=6, time_stride=25, window_size=20)
        model.eval()
        with torch.no_grad():
            logits_a, _ = model(data_a)
            logits_b, _ = model(data_b)

        self.assertFalse(torch.allclose(logits_a, logits_b))

    def test_backward_pass_runs_with_bptt_truncation(self):
        data = _make_embryo(T=220)
        model = _make_model(max_timesteps=6, time_stride=25, window_size=20, bptt_truncation=3)
        model.train()

        logits, collected = model(data)
        self.assertEqual(len(collected), 6)
        loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([1]))
        loss.backward()

        self.assertIsNotNone(model.readout_mlp[0].weight.grad)
        self.assertTrue(torch.isfinite(model.readout_mlp[0].weight.grad).all())

    def test_inactive_and_out_of_range_timesteps_are_skipped(self):
        data = _make_embryo(T=100)
        data.alive_mask[:, 50:60] = False
        model = _make_model(window_size=20)
        model.eval()

        with torch.no_grad():
            _, collected = model(data, timesteps=[-5, 0, 55, 80, 120])

        self.assertEqual(len(collected), 2)

    def test_short_sequence_still_works(self):
        data = _make_embryo(T=10)
        model = _make_model(max_timesteps=6, time_stride=25, window_size=20)
        model.eval()

        with torch.no_grad():
            logits, collected = model(data)

        self.assertEqual(logits.shape, (2,))
        self.assertEqual(len(collected), 1)


if __name__ == "__main__":
    unittest.main()
