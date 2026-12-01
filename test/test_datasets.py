import pandas as pd
import torch as th

from devograph.datasets.datasets import CETemporalGraphKNN


def test_columns_are_stored_as_node_features(tmp_path):
    raw = pd.DataFrame({
        'cell': ['a', 'b', 'c', 'd'] * 2,
        'time': [0] * 4 + [1] * 4,
        'x': [1., 2., 3., 4., 5., 6., 7., 8.],
        'y': [0.] * 8,
        'z': [0.] * 8,
        'size': [10., 20., 30., 40., 50., 60., 70., 80.],
    })
    raw.to_csv(tmp_path / 'CE_raw_data.csv')
    data_dir = str(tmp_path) + '/'

    ds = CETemporalGraphKNN(raw_dir=data_dir, save_dir=data_dir, knn_k=2,
                            columns=['x', 'size'])

    assert len(ds) == 2
    for t, g in enumerate(ds):
        frame = raw[raw.time == t]
        assert th.equal(g.ndata['x'], th.tensor(frame['x'].to_numpy()))
        assert th.equal(g.ndata['size'], th.tensor(frame['size'].to_numpy()))
