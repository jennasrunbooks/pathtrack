"""The only feature code in PathTrack (spec §4). NumPy and the standard library only.

``predict.py`` imports this module inside the service image, which has no pandas,
torch or scikit-learn, so nothing here may import them (a test checks this).

Inputs are :data:`Snapshots`: one test's server measurements as a dict of 1-D
NumPy arrays in canonical units (seconds, ms, Mbps, bytes, packets), sorted by
``t_s``. ``pathtrack.data`` builds them, from the Parquet or from ndt7 JSON, with
the same unit conversion.

The pipeline for one test at one T:

1. :func:`features_at` cuts at T (:func:`cut_at`), then returns either
   :class:`Features` (the raw per-snapshot sequence and the numeric aggregates)
   or :class:`Excluded` (fewer than 2 snapshots at or before T).
2. :func:`fit_feature_spec` computes standardization statistics and the
   country list from the **training split only**, as a plain dict for
   ``models/feature_spec.json``.
3. :func:`encode` turns :class:`Features` plus a country code into model
   inputs: the standardized sequence (GRU) and the standardized aggregate vector
   with the country one-hot (baselines, ridge, XGBoost, MLP).

"Log" features use ``log1p`` of the value, so a zero (no bytes acknowledged yet,
or BBR without a bandwidth estimate yet) stays finite.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

Snapshots = dict[str, np.ndarray]
"""One test's snapshots: canonical field name → 1-D array, sorted by ``t_s``."""

SNAPSHOT_FIELDS: tuple[str, ...] = (
    "t_s",  # s since test start
    "bytes_acked",  # bytes, cumulative
    "rtt_ms",  # ms
    "rttvar_ms",  # ms
    "min_rtt_ms",  # ms, TCP's minimum so far
    "cwnd",  # packets
    "total_retrans",  # packets, cumulative
    "bytes_retrans",  # bytes, cumulative
    "ca_state",  # Linux congestion-avoidance state, 0-4
    "rwnd_limited_s",  # s, cumulative
    "sndbuf_limited_s",  # s, cumulative
    "busy_s",  # s, cumulative
    "delivery_rate_mbps",  # Mbps
    "bbr_bw_mbps",  # Mbps
    "bbr_min_rtt_ms",  # ms
)
"""Canonical :data:`Snapshots` keys, in a fixed order."""

T_VALUES: tuple[float, ...] = (1.0, 2.0, 3.0)
"""The cut times, in seconds (spec §4)."""

MIN_SNAPSHOTS = 2
"""A test with fewer snapshots at or before T is excluded at that T."""

N_COUNTRIES = 30
"""Countries kept by name (top by training count); the rest become ``other``."""

OTHER_COUNTRY = "other"

CA_STATES: tuple[str, ...] = ("open", "disorder", "cwr", "recovery", "loss")
"""Linux ``tcp_ca_state`` values 0-4, in order, for the one-hot."""

SEQUENCE_FEATURE_NAMES: tuple[str, ...] = (
    "t",  # s
    "dt",  # s since the previous snapshot; 0 for the first
    "tput_cum",  # log1p(Mbps): 8 * bytes_acked / t
    "tput_inst",  # log1p(Mbps) over the last interval
    "bbr_bw",  # log1p(Mbps)
    "delivery_rate",  # log1p(Mbps)
    "rtt",  # ms
    "rttvar",  # ms
    "min_rtt",  # ms
    "rtt_ratio",  # rtt / min_rtt; 1 where min_rtt is 0 (no sample yet)
    "cwnd",  # log1p(packets)
    "retrans_rate",  # bytes_retrans / bytes_acked so far
    "rwnd_limited_frac",  # cumulative rwnd-limited time / t, clipped to [0, 1]
    "sndbuf_limited_frac",  # cumulative sndbuf-limited time / t, clipped to [0, 1]
    *(f"ca_{s}" for s in CA_STATES),  # one-hot
)
"""Per-snapshot sequence features (GRU input), in column order."""

AGGREGATE_NUMERIC_NAMES: tuple[str, ...] = (
    *(f"last_{n}" for n in SEQUENCE_FEATURE_NAMES),
    "tput_inst_max",  # log1p(Mbps)
    "tput_inst_slope",  # log1p(Mbps) per s, least squares over the window
    "bbr_bw_max",  # log1p(Mbps)
    "bbr_bw_slope",  # log1p(Mbps) per s
    "n_snapshots",  # count at or before T
    "dt_mean",  # s, mean gap between consecutive snapshots
    "T",  # s
)
"""Aggregate features at T before the country one-hot, in column order."""

_ONEHOT_SEQUENCE = frozenset(f"ca_{s}" for s in CA_STATES)
_ONEHOT_AGGREGATE = frozenset(f"last_ca_{s}" for s in CA_STATES)

FEATURE_SPEC_VERSION = 1


@dataclass(frozen=True)
class Features:
    """Unstandardized features of one test at one T.

    ``sequence`` has shape ``(n_snapshots, len(SEQUENCE_FEATURE_NAMES))`` and
    ``aggregate`` shape ``(len(AGGREGATE_NUMERIC_NAMES),)``; units are in the
    name lists above.
    """

    T: float
    sequence: FloatArray
    aggregate: FloatArray


@dataclass(frozen=True)
class Excluded:
    """A test with nothing to model at T. It is counted, never padded."""

    T: float
    reason: Literal["too_few_snapshots"]
    n_snapshots: int


def cut_at(snapshots: Snapshots, T: float) -> Snapshots:
    """Keep only the snapshots with ``t_s <= T`` (T in seconds).

    Nothing after T survives, so features computed from the result can't look
    past T. The input must be sorted by ``t_s``; the result shares its order.
    """
    keep = np.asarray(snapshots["t_s"]) <= T
    return {k: np.asarray(v)[keep] for k, v in snapshots.items()}


def _log1p_nonneg(x: FloatArray) -> FloatArray:
    return np.log1p(np.maximum(x, 0.0))


def _safe_div(num: FloatArray, den: FloatArray, fill: float) -> FloatArray:
    out = np.full(num.shape, fill, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _limited_frac(limited_s: FloatArray, t: FloatArray) -> FloatArray:
    """Share of elapsed time spent limited, clipped to [0, 1].

    The kernel's limited time can run slightly ahead of ``ElapsedTime`` (187
    snapshots in the extract, spec §3.4), so the raw ratio can exceed 1.
    """
    return np.clip(_safe_div(limited_s, t, 0.0), 0.0, 1.0)


def sequence_features(snapshots: Snapshots) -> FloatArray:
    """Per-snapshot features (spec §4 table) for already-cut snapshots.

    Returns a float64 array of shape ``(n, len(SEQUENCE_FEATURE_NAMES))``,
    unstandardized. Each row uses only its own snapshot and earlier ones.
    """
    t = np.asarray(snapshots["t_s"], dtype=np.float64)
    n = t.shape[0]
    bytes_acked = np.asarray(snapshots["bytes_acked"], dtype=np.float64)

    dt = np.zeros(n)
    dt[1:] = np.diff(t)

    tput_cum_mbps = _safe_div(8.0 * bytes_acked / 1e6, t, 0.0)
    # The first interval runs from the start of the test, so its rate is the
    # cumulative rate; later ones use the change in bytes over dt.
    d_bytes = np.zeros(n)
    d_bytes[1:] = np.maximum(np.diff(bytes_acked), 0.0)
    tput_inst_mbps = _safe_div(8.0 * d_bytes / 1e6, dt, 0.0)
    if n:
        tput_inst_mbps[0] = tput_cum_mbps[0]
    # Two snapshots at the same time carry the previous interval's rate.
    for i in range(1, n):
        if dt[i] <= 0:
            tput_inst_mbps[i] = tput_inst_mbps[i - 1]

    rtt = np.asarray(snapshots["rtt_ms"], dtype=np.float64)
    min_rtt = np.asarray(snapshots["min_rtt_ms"], dtype=np.float64)
    ca = np.asarray(snapshots["ca_state"]).astype(np.int64)
    onehot = (ca[:, None] == np.arange(len(CA_STATES))[None, :]).astype(np.float64)

    cols = [
        t,
        dt,
        _log1p_nonneg(tput_cum_mbps),
        _log1p_nonneg(tput_inst_mbps),
        _log1p_nonneg(np.asarray(snapshots["bbr_bw_mbps"], dtype=np.float64)),
        _log1p_nonneg(np.asarray(snapshots["delivery_rate_mbps"], dtype=np.float64)),
        rtt,
        np.asarray(snapshots["rttvar_ms"], dtype=np.float64),
        min_rtt,
        _safe_div(rtt, min_rtt, 1.0),
        _log1p_nonneg(np.asarray(snapshots["cwnd"], dtype=np.float64)),
        _safe_div(
            np.asarray(snapshots["bytes_retrans"], dtype=np.float64), bytes_acked, 0.0
        ),
        _limited_frac(np.asarray(snapshots["rwnd_limited_s"], dtype=np.float64), t),
        _limited_frac(np.asarray(snapshots["sndbuf_limited_s"], dtype=np.float64), t),
    ]
    return np.column_stack([*cols, onehot]).astype(np.float64)


def _slope(t: FloatArray, y: FloatArray) -> float:
    """Least-squares slope of y against t (per second); 0 if t doesn't vary."""
    tc = t - t.mean()
    den = float(np.dot(tc, tc))
    return float(np.dot(tc, y - y.mean()) / den) if den > 0 else 0.0


_SEQ_INDEX = {name: i for i, name in enumerate(SEQUENCE_FEATURE_NAMES)}


def aggregate_features(sequence: FloatArray, T: float) -> FloatArray:
    """Aggregates at T from a sequence of at least 2 rows (spec §4).

    Returns a float64 vector in :data:`AGGREGATE_NUMERIC_NAMES` order.
    """
    t = sequence[:, _SEQ_INDEX["t"]]
    tput_inst = sequence[:, _SEQ_INDEX["tput_inst"]]
    bbr_bw = sequence[:, _SEQ_INDEX["bbr_bw"]]
    n = sequence.shape[0]
    dt_mean = float((t[-1] - t[0]) / (n - 1)) if n > 1 else 0.0
    extra = [
        float(tput_inst.max()),
        _slope(t, tput_inst),
        float(bbr_bw.max()),
        _slope(t, bbr_bw),
        float(n),
        dt_mean,
        float(T),
    ]
    return np.concatenate([sequence[-1], np.asarray(extra)]).astype(np.float64)


def features_at(snapshots: Snapshots, T: float) -> Features | Excluded:
    """Features of one test at T seconds, or :class:`Excluded`.

    Cuts at T first, so snapshots after T never reach a feature. A test with
    fewer than :data:`MIN_SNAPSHOTS` snapshots at or before T is excluded.
    (Tests already over at T are excluded by the caller, which knows the test's
    end; see ``pathtrack.data``.)
    """
    cut = cut_at(snapshots, T)
    n = int(np.asarray(cut["t_s"]).shape[0])
    if n < MIN_SNAPSHOTS:
        return Excluded(T=float(T), reason="too_few_snapshots", n_snapshots=n)
    seq = sequence_features(cut)
    return Features(T=float(T), sequence=seq, aggregate=aggregate_features(seq, T))


def country_bucket(country: str | None, countries: Sequence[str]) -> str:
    """The country's one-hot bucket: itself if in ``countries``, else ``other``."""
    return country if country is not None and country in countries else OTHER_COUNTRY


def _mean_std(x: FloatArray, onehot: Sequence[bool]) -> tuple[list[float], list[float]]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    # One-hot columns stay 0/1.
    mask = np.asarray(onehot, dtype=bool)
    mean = np.where(mask, 0.0, mean)
    std = np.where(mask, 1.0, std)
    return [float(v) for v in mean], [float(v) for v in std]


def fit_feature_spec(
    rows: Iterable[Features],
    train_countries: Iterable[str | None],
    row_ids: Iterable[Hashable],
) -> dict[str, Any]:
    """Standardization statistics and country list, from the training split only.

    ``rows``: the training rows that were kept, at every T (each a
    :class:`Features`). ``train_countries``: one country code per training test
    (``None`` if missing), for the top-:data:`N_COUNTRIES` list. ``row_ids``:
    the test id of each row, aligned with ``rows``.

    Aggregate statistics pool all rows (all T). Sequence statistics pool each
    test's snapshots once, from its longest kept cut: a cut at a smaller T is a
    prefix of the one at a larger T, and a fast test that is already over by
    3 s still counts through its 1 or 2 s cut. One-hot columns get mean 0 and
    std 1. Returns a JSON-serializable dict (plan line 9 writes it to
    ``models/feature_spec.json``).
    """
    rows = list(rows)
    row_ids = list(row_ids)
    if not rows:
        raise ValueError("fit_feature_spec needs at least one training row")
    if len(row_ids) != len(rows):
        raise ValueError(f"{len(row_ids)} row_ids for {len(rows)} rows")
    counts = Counter(c for c in train_countries if c)
    # Ties broken by code, so the list doesn't depend on row order.
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    countries = [c for c, _ in ranked[:N_COUNTRIES]]

    longest: dict[Hashable, Features] = {}
    for tid, r in zip(row_ids, rows, strict=True):
        if tid not in longest or r.T > longest[tid].T:
            longest[tid] = r
    seq = np.concatenate([r.sequence for r in longest.values()], axis=0)
    agg = np.stack([r.aggregate for r in rows])
    seq_mean, seq_std = _mean_std(
        seq, [n in _ONEHOT_SEQUENCE for n in SEQUENCE_FEATURE_NAMES]
    )
    agg_mean, agg_std = _mean_std(
        agg, [n in _ONEHOT_AGGREGATE for n in AGGREGATE_NUMERIC_NAMES]
    )
    country_cols = [f"country_{c}" for c in [*countries, OTHER_COUNTRY]]
    return {
        "version": FEATURE_SPEC_VERSION,
        "T_values": list(T_VALUES),
        "min_snapshots": MIN_SNAPSHOTS,
        "sequence_features": list(SEQUENCE_FEATURE_NAMES),
        "sequence_mean": seq_mean,
        "sequence_std": seq_std,
        "aggregate_features": [*AGGREGATE_NUMERIC_NAMES, *country_cols],
        "aggregate_mean": agg_mean + [0.0] * len(country_cols),
        "aggregate_std": agg_std + [1.0] * len(country_cols),
        "countries": countries,
        "n_train_rows": len(rows),
        "n_train_tests": len(longest),
    }


def encode(
    features: Features, country: str | None, spec: Mapping[str, Any]
) -> tuple[FloatArray, FloatArray]:
    """Model inputs for one row: ``(sequence, aggregate)``, both standardized.

    ``sequence`` has shape ``(n, len(spec["sequence_features"]))`` (GRU);
    ``aggregate`` has shape ``(len(spec["aggregate_features"]),)``: the numeric
    aggregates followed by the country one-hot (top countries, then ``other``).
    """
    if list(spec["sequence_features"]) != list(SEQUENCE_FEATURE_NAMES):
        raise ValueError("feature spec doesn't match SEQUENCE_FEATURE_NAMES")
    names = list(spec["aggregate_features"])
    if names[: len(AGGREGATE_NUMERIC_NAMES)] != list(AGGREGATE_NUMERIC_NAMES):
        raise ValueError("feature spec doesn't match AGGREGATE_NUMERIC_NAMES")
    countries = list(spec["countries"])
    bucket = country_bucket(country, countries)
    onehot = np.asarray(
        [1.0 if c == bucket else 0.0 for c in [*countries, OTHER_COUNTRY]]
    )
    seq = (features.sequence - np.asarray(spec["sequence_mean"])) / np.asarray(
        spec["sequence_std"]
    )
    raw_agg = np.concatenate([features.aggregate, onehot])
    agg = (raw_agg - np.asarray(spec["aggregate_mean"])) / np.asarray(
        spec["aggregate_std"]
    )
    if not (np.all(np.isfinite(seq)) and np.all(np.isfinite(agg))):
        raise ValueError("non-finite feature value")
    return seq.astype(np.float64), agg.astype(np.float64)
