"""Tests for the default paths, conv names and saving of embeddings."""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pytest

from config import Config
from evaluate import save_embeddings
from model import DynGrowingHNN


def test_default_csv_exists():
    assert os.path.isfile(os.path.join(os.path.dirname(__file__), Config.csv_path))


@pytest.mark.parametrize("path", ["emb.npy", "new_folder/emb.npy"])
def test_save_embeddings(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    embeds = np.arange(6.0).reshape(1, 2, 3)
    save_embeddings(embeds, path)
    np.testing.assert_array_equal(np.load(path), embeds)


@pytest.mark.parametrize("conv_type", ["gnn", "u", ""])
def test_unknown_conv_type_is_rejected(conv_type):
    with pytest.raises(ValueError):
        DynGrowingHNN(conv_type=conv_type)


def test_ugnn_is_accepted():
    DynGrowingHNN(conv_type="ugnn")
