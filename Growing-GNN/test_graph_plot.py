"""Test for Graph.plot()."""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from graph import Graph


def test_plot_returns_an_rgb_image():
    graph = Graph(torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), {0: [1]}, {0: "P1", 1: "AB"})
    fig = plt.figure(figsize=(4, 3), dpi=50)
    image = graph.plot(fig=fig)
    plt.close(fig)
    assert image.shape == (150, 200, 3)
    assert image.dtype == np.uint8
    assert image.min() < image.max()
