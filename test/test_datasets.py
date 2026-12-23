import pandas as pd
import torch as th

from devograph.datasets.datasets import CETemporalGraphKNN, to_temporal_directed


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


def test_to_temporal_directed_links_same_cell_across_frames(tmp_path):
    # AB and P1 persist from frame 0 to frame 1; AB then divides into ABa/ABp.
    # P1 has no entry in the lineage file.
    raw = pd.DataFrame({
        'cell': ['AB', 'P1', 'AB', 'P1', 'ABa', 'ABp', 'P1'],
        'time': [0, 0, 1, 1, 2, 2, 2],
        'x': [0., 10., 0., 10., -1., 1., 10.],
        'y': [0.] * 7,
        'z': [0.] * 7,
        'size': [1.] * 7,
    })
    raw.to_csv(tmp_path / 'CE_raw_data.csv')
    lineage = pd.DataFrame({'daughter': ['AB', 'ABa', 'ABp'],
                            'mother': ['P0', 'AB', 'AB']})
    lineage.to_csv(tmp_path / 'lineage.csv')
    data_dir = str(tmp_path) + '/'

    ds = CETemporalGraphKNN(raw_dir=data_dir, save_dir=data_dir, knn_k=1)
    res_g, interval = to_temporal_directed(ds, tmp_path / 'lineage.csv')

    names = [c for frame in ds.info['cell'] for c in frame]

    def cross_frame_edges(a, b):
        (a0, a1), (b0, b1) = interval[a], interval[b]
        src, dst = res_g.edges()
        return {(names[s], names[d]) for s, d in zip(src.tolist(), dst.tolist())
                if a0 <= s < a1 and b0 <= d < b1}

    assert cross_frame_edges(0, 1) == {('AB', 'AB'), ('P1', 'P1')}
    assert cross_frame_edges(1, 2) == {('AB', 'ABa'), ('AB', 'ABp'), ('P1', 'P1')}
