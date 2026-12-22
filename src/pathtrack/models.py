"""Baselines, and neural networks with their training loop (spec §5.2). Needs torch.

Imported by ``notebook.ipynb`` and ``train.py``, never by ``predict.py``:
serving runs the exported ONNX model, and the service image has no torch.

Both networks predict ``log(MeanThroughputMbps)`` (shape ``(batch,)``) from the
encoded features ``features.encode`` returns, already standardized with
training-split statistics:

- :class:`MLP`: the aggregate vector at T (numeric aggregates + country one-hot),
  the same inputs as ridge and XGBoost.
- :class:`GRUNet`: the per-snapshot sequence up to T (variable length, run as a
  packed sequence, with ``dt`` as one of its columns), plus a few static inputs
  (``T`` and the country one-hot) joined to the GRU's last hidden state before
  the output layer.

:func:`fit` trains either one with Adam and Huber loss, scores the validation
set after every epoch, stops early on the validation key (lower is better) and
returns the network with its best epoch's weights.

The no-ML baselines, :func:`baseline_a` and :func:`baseline_b`, read their
prediction straight from the raw aggregates at T.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from pathtrack.features import AGGREGATE_NUMERIC_NAMES

SEED = 42

_TPUT_CUM = AGGREGATE_NUMERIC_NAMES.index("last_tput_cum")
_BBR_BW = AGGREGATE_NUMERIC_NAMES.index("last_bbr_bw")


def baseline_a(aggregates: np.ndarray) -> np.ndarray:
    """Baseline A, "throughput so far": mean throughput up to T, in Mbps.

    ``aggregates``: raw (not standardized) ``Features.aggregate`` rows, shape
    ``(n, len(AGGREGATE_NUMERIC_NAMES))``. Raises ``ValueError`` if a row has no
    bytes acknowledged yet, because a prediction must be > 0.
    """
    mbps = np.expm1(aggregates[:, _TPUT_CUM])
    if (mbps <= 0).any():
        raise ValueError("baseline A predicted 0 Mbps")
    return mbps


def baseline_b(aggregates: np.ndarray) -> np.ndarray:
    """Baseline B: BBR's bandwidth estimate at T, in Mbps.

    Same input as :func:`baseline_a`, which it falls back to where BBR has no
    estimate yet (0), so both baselines cover the same tests.
    """
    mbps = np.expm1(aggregates[:, _BBR_BW])
    return np.where(mbps > 0, mbps, baseline_a(aggregates))


Kind = Literal["mlp", "gru"]


@dataclass(frozen=True)
class NNConfig:
    """One neural-network variation (spec §5.2 table) plus training settings.

    ``size`` is the dense width for the MLP (and of its extra layer), or the
    GRU's hidden size (and of its extra dense layer). ``extra_layer`` adds one
    more dense layer (ReLU, then dropout) before the output. ``dropout`` is the
    rate after every hidden layer (MLP) or after the GRU state and the extra
    layer (GRU); 0 means none. ``lr`` is Adam's learning rate. Early stopping
    ends training after ``patience`` epochs without a better validation key, or
    at ``max_epochs``.
    """

    kind: Kind
    size: int = 64
    extra_layer: bool = False
    dropout: float = 0.0
    lr: float = 1e-3
    batch_size: int = 512
    max_epochs: int = 40
    patience: int = 5
    huber_delta: float = 1.0


class MLP(nn.Module):
    """Dense network on the aggregate vector: ``(batch, n_in)`` → ``(batch,)``."""

    def __init__(self, n_in: int, cfg: NNConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(n_in, cfg.size), nn.ReLU()]
        if cfg.dropout > 0:
            layers.append(nn.Dropout(cfg.dropout))
        if cfg.extra_layer:
            layers += [nn.Linear(cfg.size, cfg.size), nn.ReLU()]
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
        layers.append(nn.Linear(cfg.size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, agg: torch.Tensor) -> torch.Tensor:
        return self.net(agg).squeeze(-1)


class GRUNet(nn.Module):
    """GRU on the snapshot sequence, with static inputs joined to its last state.

    ``forward(seq, lengths, static)``: ``seq`` is ``(batch, max_len, n_seq)``,
    zero-padded after each sequence's end; ``lengths`` ``(batch,)`` int64, each
    ≥ 1; ``static`` ``(batch, n_static)``. Returns ``(batch,)``. The sequence is
    packed, so padding never reaches the GRU.
    """

    def __init__(self, n_seq: int, n_static: int, cfg: NNConfig) -> None:
        super().__init__()
        self.gru = nn.GRU(n_seq, cfg.size, batch_first=True)
        self.state_dropout: nn.Module = (
            nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        )
        width = cfg.size + n_static
        head: list[nn.Module] = []
        if cfg.extra_layer:
            head += [nn.Linear(width, cfg.size), nn.ReLU()]
            if cfg.dropout > 0:
                head.append(nn.Dropout(cfg.dropout))
            width = cfg.size
        head.append(nn.Linear(width, 1))
        self.head = nn.Sequential(*head)

    def forward(
        self, seq: torch.Tensor, lengths: torch.Tensor, static: torch.Tensor
    ) -> torch.Tensor:
        packed = pack_padded_sequence(
            seq, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.gru(packed)  # (1, batch, hidden), in the input's order
        h = self.state_dropout(h_n[-1])
        return self.head(torch.cat([h, static], dim=1)).squeeze(-1)


@dataclass
class NNData:
    """One set's network inputs, aligned row by row (one row = one test at one T).

    ``y``: ``log(Mbps)`` target. ``agg``: MLP input ``(n, n_agg)``. ``seq``:
    zero-padded sequences ``(n, max_len, n_seq)`` with ``lengths`` ``(n,)``.
    ``static``: GRU static inputs ``(n, n_static)``. All float32 except
    ``lengths`` (int64).
    """

    y: npt.NDArray[np.float32]
    agg: npt.NDArray[np.float32]
    seq: npt.NDArray[np.float32]
    lengths: npt.NDArray[np.int64]
    static: npt.NDArray[np.float32]

    def __len__(self) -> int:
        return int(self.y.shape[0])


def pad_sequences(
    seqs: Sequence[np.ndarray],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Stack variable-length ``(n_i, n_features)`` arrays into a zero-padded
    ``(n, max n_i, n_features)`` float32 array, plus the lengths."""
    if not seqs:
        raise ValueError("pad_sequences needs at least one sequence")
    lengths = np.array([s.shape[0] for s in seqs], dtype=np.int64)
    if lengths.min() < 1:
        raise ValueError("every sequence needs at least one row")
    out = np.zeros((len(seqs), int(lengths.max()), seqs[0].shape[1]), np.float32)
    for i, s in enumerate(seqs):
        out[i, : s.shape[0]] = s
    return out, lengths


def build(cfg: NNConfig, data: NNData) -> nn.Module:
    """A fresh, untrained network for ``cfg`` sized to ``data``'s inputs."""
    if cfg.kind == "mlp":
        return MLP(data.agg.shape[1], cfg)
    return GRUNet(data.seq.shape[2], data.static.shape[1], cfg)


def _forward(model: nn.Module, data: NNData, idx: np.ndarray) -> torch.Tensor:
    if isinstance(model, MLP):
        return model(torch.from_numpy(data.agg[idx]))
    lengths = data.lengths[idx]
    seq = data.seq[idx, : int(lengths.max())]
    return model(
        torch.from_numpy(seq),
        torch.from_numpy(lengths),
        torch.from_numpy(data.static[idx]),
    )


def predict(model: nn.Module, data: NNData, batch_size: int = 4096) -> np.ndarray:
    """``log(Mbps)`` predictions for every row of ``data``, in order (float64)."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(data), batch_size):
            idx = np.arange(start, min(start + batch_size, len(data)))
            out.append(_forward(model, data, idx).numpy())
    return np.concatenate(out).astype(np.float64)


@dataclass
class FitResult:
    """A trained network and how training went.

    ``history``: one dict per epoch (``epoch``, ``train_loss``, ``key``).
    ``best_key``: the validation key of the kept weights (lower is better).
    """

    model: nn.Module
    cfg: NNConfig
    seed: int
    best_epoch: int
    best_key: tuple[float, ...]
    seconds: float
    history: list[dict] = field(default_factory=list)


def fit(
    cfg: NNConfig,
    train: NNData,
    val: NNData,
    val_key: Callable[[np.ndarray], tuple[float, ...]],
    seed: int = SEED,
    checkpoint: Path | None = None,
) -> FitResult:
    """Train one network; keep the epoch with the lowest ``val_key``.

    ``val_key`` maps the validation ``log(Mbps)`` predictions to a tuple
    compared lexicographically, lower is better (in the notebook: MdRE at
    T = 1 s, then T = 2 s). Training is seeded by ``seed`` (weights and batch
    order). If ``checkpoint`` is given, the best weights and the config are
    saved there with ``torch.save``.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build(cfg, train)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.HuberLoss(delta=cfg.huber_delta)
    y_train = torch.from_numpy(train.y)

    start = time.perf_counter()
    best_key: tuple[float, ...] | None = None
    best_state: dict | None = None
    best_epoch, since_best, history = 0, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=gen).numpy()
        total = 0.0
        for b in range(0, len(train), cfg.batch_size):
            idx = order[b : b + cfg.batch_size]
            loss = loss_fn(_forward(model, train, idx), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        key = tuple(float(k) for k in val_key(predict(model, val)))
        history.append({"epoch": epoch, "train_loss": total / len(train), "key": key})
        if not np.all(np.isfinite(key)):
            break  # diverged; keep the best epoch so far
        if best_key is None or key < best_key:
            best_key, best_epoch, since_best = key, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            since_best += 1
            if since_best >= cfg.patience:
                break
    if best_state is None or best_key is None:
        raise RuntimeError(f"{cfg} produced no finite validation score")
    model.load_state_dict(best_state)
    model.eval()
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(cfg),
                "seed": seed,
                "epoch": best_epoch,
                "state_dict": best_state,
            },
            checkpoint,
        )
    return FitResult(
        model=model,
        cfg=cfg,
        seed=seed,
        best_epoch=best_epoch,
        best_key=best_key,
        seconds=time.perf_counter() - start,
        history=history,
    )
