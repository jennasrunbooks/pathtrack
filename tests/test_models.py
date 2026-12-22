"""models.py: shapes, padding invariance, seeded training, best-epoch checkpoints."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pathtrack import features as F
from pathtrack import models as M

N_SEQ, N_STATIC, N_AGG = 19, 3, 7


def _data(n: int = 64, seed: int = 0) -> M.NNData:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(2, 8, size=n)
    seqs = [rng.normal(size=(k, N_SEQ)) for k in lengths]
    seq, lens = M.pad_sequences(seqs)
    agg = rng.normal(size=(n, N_AGG)).astype(np.float32)
    y = (agg[:, 0] + seq[np.arange(n), lens - 1, 0]).astype(np.float32)
    static = rng.normal(size=(n, N_STATIC)).astype(np.float32)
    return M.NNData(y=y, agg=agg, seq=seq, lengths=lens, static=static)


def test_pad_sequences() -> None:
    seq, lengths = M.pad_sequences([np.ones((2, 3)), 2 * np.ones((4, 3))])
    assert seq.shape == (2, 4, 3) and seq.dtype == np.float32
    assert lengths.tolist() == [2, 4]
    assert np.all(seq[0, 2:] == 0) and np.all(seq[1] == 2)
    with pytest.raises(ValueError):
        M.pad_sequences([])
    with pytest.raises(ValueError):
        M.pad_sequences([np.ones((0, 3))])


@pytest.mark.parametrize("extra_layer", [False, True])
@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_shapes(extra_layer: bool, dropout: float) -> None:
    d = _data(16)
    for kind in ("mlp", "gru"):
        cfg = M.NNConfig(kind, size=8, extra_layer=extra_layer, dropout=dropout)
        torch.manual_seed(0)
        assert M.predict(M.build(cfg, d), d).shape == (16,)


def test_gru_ignores_padding() -> None:
    # Extra zero (or garbage) padding after a sequence's end must not change the
    # output: the sequence is packed.
    d = _data(8)
    torch.manual_seed(0)
    net = M.build(M.NNConfig("gru", size=8), d).eval()
    wide = np.concatenate([d.seq, np.full((8, 5, N_SEQ), 99.0, np.float32)], axis=1)
    with torch.no_grad():
        a = net(
            torch.from_numpy(d.seq),
            torch.from_numpy(d.lengths),
            torch.from_numpy(d.static),
        )
        b = net(
            torch.from_numpy(wide),
            torch.from_numpy(d.lengths),
            torch.from_numpy(d.static),
        )
        # One row alone gives the same answer as in the batch.
        c = net(
            torch.from_numpy(d.seq[:1, : d.lengths[0]]),
            torch.from_numpy(d.lengths[:1]),
            torch.from_numpy(d.static[:1]),
        )
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[:1], c)


def _mse_key(val: M.NNData):
    return lambda pred: (float(np.mean((pred - val.y) ** 2)),)


@pytest.mark.parametrize("kind", ["mlp", "gru"])
def test_fit_is_seeded_and_keeps_best_epoch(kind, tmp_path) -> None:
    train, val = _data(128, seed=1), _data(64, seed=2)
    cfg = M.NNConfig(kind, size=8, batch_size=32, max_epochs=6, patience=2, lr=1e-2)
    ckpt = tmp_path / "best.pt"
    a = M.fit(cfg, train, val, _mse_key(val), seed=42, checkpoint=ckpt)
    b = M.fit(cfg, train, val, _mse_key(val), seed=42)
    np.testing.assert_array_equal(M.predict(a.model, val), M.predict(b.model, val))
    # The kept weights are the best epoch's, and score its key.
    keys = [h["key"] for h in a.history]
    assert a.best_key == min(keys)
    assert a.history[a.best_epoch - 1]["key"] == a.best_key
    assert _mse_key(val)(M.predict(a.model, val)) == pytest.approx(a.best_key)
    saved = torch.load(ckpt)
    assert saved["epoch"] == a.best_epoch and saved["config"]["kind"] == kind
    # Another seed gives other weights.
    c = M.fit(cfg, train, val, _mse_key(val), seed=43)
    assert not np.array_equal(M.predict(a.model, val), M.predict(c.model, val))


def test_baselines_read_the_aggregates() -> None:
    names = F.AGGREGATE_NUMERIC_NAMES
    agg = np.zeros((2, len(names)))
    agg[:, names.index("last_tput_cum")] = np.log1p([10.0, 20.0])
    agg[:, names.index("last_bbr_bw")] = np.log1p([15.0, 0.0])
    assert M.baseline_a(agg) == pytest.approx([10.0, 20.0])
    # No BBR estimate in the second row: baseline B falls back to A.
    assert M.baseline_b(agg) == pytest.approx([15.0, 20.0])
    with pytest.raises(ValueError, match="0 Mbps"):
        M.baseline_a(np.zeros((1, len(names))))
