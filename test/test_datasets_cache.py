import pandas as pd
import pytest

from devograph.datasets.datasets import CETemporalGraphKNN


@pytest.fixture
def data_dir(tmp_path):
    raw = pd.DataFrame({
        'cell': ['a', 'b', 'c', 'd'] * 3,
        'time': [0] * 4 + [1] * 4 + [2] * 4,
        'x': [float(i) for i in range(12)],
        'y': [0.] * 12,
        'z': [0.] * 12,
        'size': [1.] * 12,
    })
    raw.to_csv(tmp_path / 'CE_raw_data.csv')
    return str(tmp_path) + '/'


def build(data_dir, **kwargs):
    return CETemporalGraphKNN(raw_dir=data_dir, save_dir=data_dir, **kwargs)


def test_cache_is_not_reused_for_different_settings(data_dir):
    first = build(data_dir, time_end=1, knn_k=1, columns=['size'])
    assert len(first) == 2

    second = build(data_dir, time_end=2, knn_k=2, columns=['size', 'x'])
    assert len(second) == 3
    assert second.info['time_end'] == 2
    assert 'x' in second[0].ndata
    assert second[0].num_edges() == 4 * 2


def test_cache_is_reused_for_same_settings(data_dir, monkeypatch):
    build(data_dir, time_end=1, knn_k=1, columns=['size'])

    def fail(self):
        raise AssertionError('process() should not run when a cache exists')

    monkeypatch.setattr(CETemporalGraphKNN, 'process', fail)
    cached = build(data_dir, time_end=1, knn_k=1, columns=['size'])
    assert len(cached) == 2
