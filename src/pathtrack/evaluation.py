"""The only split and metric code in PathTrack (spec §5.1, §5.3).

Splits are never random: tests from the same network and server are correlated.

1. :func:`asn_holdout` sets aside 10% of client ASNs, chosen by a stable hash,
   **before** the time split. Tests with no ASN form one more "network".
2. :func:`time_split` splits the rest by test date: train Oct 26–Nov 8,
   validation Nov 9–15, test Nov 16–22.

:func:`split` does both. Metrics are in Mbps (after ``exp`` of a log-scale
prediction), and :func:`report_by_t` adds the share of tests excluded at each T.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import pandas as pd

HOLDOUT_PERCENT = 10
NULL_ASN_KEY = "none"  # hash key for tests with no ASN: one bucket together

SPLIT_DATES: dict[str, tuple[date, date]] = {
    "train": (date(2026, 10, 26), date(2026, 11, 8)),
    "validation": (date(2026, 11, 9), date(2026, 11, 15)),
    "test": (date(2026, 11, 16), date(2026, 11, 22)),
}
"""Inclusive date ranges of the time split (spec §5.3)."""

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test", "asn_holdout")
"""The four disjoint sets. ``split`` also returns ``asn_holdout_ex_largest``."""

WITHIN = 0.15  # "share within ±15%"

THROUGHPUT_BUCKETS: dict[str, tuple[float, float]] = {
    "<10": (0.0, 10.0),
    "10-100": (10.0, 100.0),
    "100-500": (100.0, 500.0),
    ">500": (500.0, math.inf),
}
"""Final-throughput buckets in Mbps (spec §5.1); each includes its lower edge."""


def _asn_key(asn: object) -> str:
    """Decimal string of an ASN, or ``"none"`` if it's missing (None, NaN, NA)."""
    if isinstance(asn, int | np.integer):
        return str(int(asn))
    if isinstance(asn, float | np.floating):
        return NULL_ASN_KEY if math.isnan(asn) else str(int(asn))
    if asn is None or type(asn).__name__ == "NAType":  # pandas.NA
        return NULL_ASN_KEY
    raise TypeError(f"ASN must be an integer or missing, got {asn!r}")


def asn_bucket(asn: object) -> int:
    """Hash bucket 0-99 of an ASN: SHA-256 of its decimal string, mod 100.

    A missing ASN hashes the string ``"none"``, so all such tests land in one
    bucket together (held out together or kept together). Stable across runs
    and machines, unlike Python's ``hash``.
    """
    digest = hashlib.sha256(_asn_key(asn).encode()).digest()
    return int.from_bytes(digest, "big") % 100


def is_holdout_asn(asn: object) -> bool:
    """True if the ASN is in the hold-out: bucket < 10, about 10% of ASNs."""
    return asn_bucket(asn) < HOLDOUT_PERCENT


def asn_holdout(tests: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``tests`` into ``(kept, held_out)`` by :func:`is_holdout_asn`.

    ``tests`` needs an ``asn`` column (nullable int). Every test of a held-out
    ASN is held out, whatever its date.
    """
    mask = np.fromiter((is_holdout_asn(a) for a in tests["asn"]), bool, len(tests))
    return (
        tests.loc[~mask].reset_index(drop=True),
        tests.loc[mask].reset_index(drop=True),
    )


@dataclass(frozen=True)
class HoldoutSummary:
    """Size of the ASN hold-out and how much its largest ASN dominates it."""

    n_tests: int
    n_asns: int  # distinct non-null ASNs
    n_null_asn_tests: int  # tests with no ASN that are in the hold-out
    largest_asn: int | None
    largest_asn_tests: int
    largest_asn_share: float  # of hold-out tests


def holdout_summary(held_out: pd.DataFrame) -> HoldoutSummary:
    """Counts for the README and PR: tests, ASNs, null-ASN tests, largest ASN."""
    asn = held_out["asn"]
    counts = asn.dropna().value_counts()
    largest = int(counts.index[0]) if len(counts) else None
    top = int(counts.iloc[0]) if len(counts) else 0
    n = len(held_out)
    return HoldoutSummary(
        n_tests=n,
        n_asns=int(counts.size),
        n_null_asn_tests=int(np.count_nonzero(asn.isna().to_numpy())),
        largest_asn=largest,
        largest_asn_tests=top,
        largest_asn_share=top / n if n else 0.0,
    )


def without_largest_asn(held_out: pd.DataFrame) -> pd.DataFrame:
    """The hold-out minus every test of its largest ASN (decision of Dec 15).

    Hold-out results are reported with and without the largest ASN (spec §5.3),
    because one ISP (AS7922, 32% of the hold-out) can dominate them. Tests with
    no ASN are kept. Returns ``held_out`` unchanged if it has no ASN at all.
    """
    largest = holdout_summary(held_out).largest_asn
    if largest is None:
        return held_out.reset_index(drop=True)
    keep = (held_out["asn"] != largest).fillna(True).to_numpy(dtype=bool)
    return held_out.loc[keep].reset_index(drop=True)


def time_split(tests: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split by test date into ``train``, ``validation`` and ``test``.

    ``tests["date"]`` holds ``datetime.date`` values. Raises ``ValueError`` if a
    test falls outside Oct 26–Nov 22, 2026, so no row is silently dropped.
    """
    d = tests["date"]
    out: dict[str, pd.DataFrame] = {}
    assigned = np.zeros(len(tests), dtype=bool)
    for name, (lo, hi) in SPLIT_DATES.items():
        mask = ((d >= lo) & (d <= hi)).to_numpy()
        out[name] = tests.loc[mask].reset_index(drop=True)
        assigned |= mask
    if not assigned.all():
        raise ValueError(f"{int((~assigned).sum())} tests outside the split window")
    return out


def split(tests: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The evaluation sets: ``train``, ``validation``, ``test``, ``asn_holdout``,
    and ``asn_holdout_ex_largest`` (the hold-out without its largest ASN).

    The ASN hold-out is removed first, then the rest is split by date. The last
    set is a subset of ``asn_holdout``, not a fifth partition.
    """
    kept, held_out = asn_holdout(tests)
    return {
        **time_split(kept),
        "asn_holdout": held_out,
        "asn_holdout_ex_largest": without_largest_asn(held_out),
    }


FloatArray = npt.NDArray[np.float64]


def relative_errors(
    y_true_mbps: npt.ArrayLike, y_pred_mbps: npt.ArrayLike
) -> FloatArray:
    """``|ŷ − y| / y`` per test, both in Mbps (y > 0)."""
    y = np.asarray(y_true_mbps, dtype=np.float64)
    p = np.asarray(y_pred_mbps, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: {y.shape} vs {p.shape}")
    if (y <= 0).any():
        raise ValueError("targets must be > 0 Mbps")
    return np.abs(p - y) / y


@dataclass(frozen=True)
class Metrics:
    """Spec §5.1 metrics for one set at one T. Errors are fractions (0.25 = 25%)."""

    n: int
    mdre: float  # median relative error, in Mbps
    p90_re: float  # 90th percentile relative error
    within_15: float  # share of tests with relative error ≤ 15%
    mae_log: float  # mean |log ŷ − log y|


def metrics(y_true_mbps: npt.ArrayLike, y_pred_mbps: npt.ArrayLike) -> Metrics:
    """Median and p90 relative error, share within ±15%, and log-scale MAE.

    Both inputs in Mbps; predictions must be > 0 (``exp`` of a log prediction
    always is).
    """
    y = np.asarray(y_true_mbps, dtype=np.float64)
    p = np.asarray(y_pred_mbps, dtype=np.float64)
    rel = relative_errors(y, p)
    if rel.size == 0:
        raise ValueError("no predictions to score")
    if (p <= 0).any():
        raise ValueError("predictions must be > 0 Mbps")
    return Metrics(
        n=int(rel.size),
        mdre=float(np.median(rel)),
        p90_re=float(np.quantile(rel, 0.9)),
        within_15=float(np.mean(rel <= WITHIN)),
        mae_log=float(np.mean(np.abs(np.log(p) - np.log(y)))),
    )


@dataclass(frozen=True)
class ExclusionCounts:
    """Tests of one set at one T: total, and how many were excluded and why."""

    n_total: int
    n_test_over: int  # final time ≤ T: nothing left to predict
    n_too_few: int  # fewer than 2 snapshots at or before T

    @property
    def n_kept(self) -> int:
        return self.n_total - self.n_test_over - self.n_too_few

    @property
    def share_test_over(self) -> float:
        return self.n_test_over / self.n_total if self.n_total else 0.0

    @property
    def share_too_few(self) -> float:
        return self.n_too_few / self.n_total if self.n_total else 0.0

    @property
    def share_excluded(self) -> float:
        return self.share_test_over + self.share_too_few


def report_by_t(
    per_t: Mapping[float, tuple[npt.ArrayLike, npt.ArrayLike, ExclusionCounts]],
) -> list[dict[str, Any]]:
    """One row per T: the metrics plus the exclusions.

    ``per_t`` maps T (s) to ``(y_true_mbps, y_pred_mbps, counts)`` for the kept
    tests. Returns plain dicts sorted by T, ready for a DataFrame or JSON.
    """
    rows: list[dict[str, Any]] = []
    for T in sorted(per_t):
        y, p, counts = per_t[T]
        m = metrics(y, p)
        if m.n != counts.n_kept:
            raise ValueError(f"T={T}: {m.n} predictions but {counts.n_kept} kept")
        rows.append(
            {
                "T": float(T),
                **asdict(m),
                "n_total": counts.n_total,
                "n_test_over": counts.n_test_over,
                "n_too_few": counts.n_too_few,
                "share_test_over": counts.share_test_over,
                "share_too_few": counts.share_too_few,
                "share_excluded": counts.share_excluded,
            }
        )
    return rows


def date_folds(dates: Iterable[date], n_folds: int) -> npt.NDArray[np.int64]:
    """Fold number (0 to ``n_folds`` - 1) of each row, for cross-fitting on train.

    Each fold is a block of consecutive dates, so rows that share a date (and
    all the cuts T of one test) always share a fold. Not random (spec §5.3).
    Raises ``ValueError`` if there are fewer distinct dates than folds.
    """
    dates = list(dates)
    distinct = sorted(set(dates))
    if not 2 <= n_folds <= len(distinct):
        raise ValueError(f"{n_folds} folds for {len(distinct)} distinct dates")
    blocks = np.array_split(np.arange(len(distinct)), n_folds)
    fold_of = {distinct[i]: k for k, block in enumerate(blocks) for i in block}
    return np.array([fold_of[d] for d in dates], dtype=np.int64)


@dataclass(frozen=True)
class EarlyStopMetrics:
    """One early-stop threshold on one set. Shares and errors are fractions."""

    threshold: float
    n: int  # all tests of the set
    stopped: float  # share of tests stopped early
    bytes_saved: float  # 1 - total bytes sent / total bytes of the full tests
    bytes_saved_mean: float  # mean over tests of 1 - bytes sent / full bytes
    over_15: float  # share of *stopped* tests with error > 15%; NaN if none
    mdre: float  # median relative error, a test that ran to the end counting as 0
    mdre_stopped: float  # median relative error of the stopped tests; NaN if none


def early_stop_metrics(
    p_within: npt.ArrayLike,
    rel_err: npt.ArrayLike,
    bytes_at_t: npt.ArrayLike,
    final_bytes: npt.ArrayLike,
    threshold: float,
) -> EarlyStopMetrics:
    """Bytes saved against error when tests stop at the first confident T.

    ``p_within``, ``rel_err`` and ``bytes_at_t`` have one row per test and one
    column per T, in increasing T: the predicted probability that the error is
    within ±15%, the relative error (fraction), and the bytes acknowledged at
    the last snapshot at or before T. All three are NaN where the test is
    excluded at T, and it can't stop there. ``final_bytes`` holds each full
    test's bytes.

    A test stops at the first T with ``p_within >= threshold``. A test that
    never stops runs to the end: error 0, no bytes saved.
    """
    p = np.asarray(p_within, dtype=np.float64)
    err = np.asarray(rel_err, dtype=np.float64)
    sent_at = np.asarray(bytes_at_t, dtype=np.float64)
    full = np.asarray(final_bytes, dtype=np.float64)
    if p.ndim != 2 or not p.shape == err.shape == sent_at.shape:
        raise ValueError(f"shape mismatch: {p.shape}, {err.shape}, {sent_at.shape}")
    if full.shape != (p.shape[0],) or full.size == 0:
        raise ValueError(f"{full.shape} final_bytes for {p.shape[0]} tests")
    stop_at = p >= threshold  # False where NaN
    if not (np.isfinite(err[stop_at]).all() and np.isfinite(sent_at[stop_at]).all()):
        raise ValueError("a test stops at a T with no error or byte count")

    stops = stop_at.any(axis=1)
    first = stop_at.argmax(axis=1)
    rows = np.arange(len(full))
    error = np.where(stops, err[rows, first], 0.0)
    sent = np.where(stops, sent_at[rows, first], full)
    return EarlyStopMetrics(
        threshold=float(threshold),
        n=len(full),
        stopped=float(stops.mean()),
        bytes_saved=float(1 - sent.sum() / full.sum()),
        bytes_saved_mean=float(np.mean(1 - sent / full)),
        over_15=float(np.mean(error[stops] > WITHIN)) if stops.any() else math.nan,
        mdre=float(np.median(error)),
        mdre_stopped=float(np.median(error[stops])) if stops.any() else math.nan,
    )


def throughput_buckets(y_true_mbps: npt.ArrayLike) -> list[str]:
    """The :data:`THROUGHPUT_BUCKETS` label of each test's final Mbps (> 0)."""
    y = np.asarray(y_true_mbps, dtype=np.float64)
    edges = [lo for lo, _ in THROUGHPUT_BUCKETS.values()][1:]
    labels = list(THROUGHPUT_BUCKETS)
    return [labels[i] for i in np.digitize(y, edges)]


def report_by_group(
    y_true_mbps: npt.ArrayLike,
    y_pred_mbps: npt.ArrayLike,
    group_of: Sequence[str | None],
    groups: Sequence[str],
) -> list[dict[str, Any]]:
    """Metrics within each of ``groups``, in that order, for one set at one T.

    ``group_of`` gives each test's group; tests in no listed group are left out.
    A group without tests is skipped. Both throughputs in Mbps.
    """
    y = np.asarray(y_true_mbps, dtype=np.float64)
    p = np.asarray(y_pred_mbps, dtype=np.float64)
    if not len(y) == len(p) == len(group_of):
        raise ValueError(f"{len(y)} targets, {len(p)} predictions, {len(group_of)}")
    rows = []
    for group in groups:
        mask = np.fromiter((g == group for g in group_of), bool, len(group_of))
        if mask.any():
            rows.append({"group": group, **asdict(metrics(y[mask], p[mask]))})
    return rows


def bytes_share(
    bytes_at_t: npt.ArrayLike, final_bytes: npt.ArrayLike
) -> dict[str, float]:
    """Bytes sent by T as a fraction of the full test, over one set's tests.

    ``median_share``: the median of each test's own share. ``share_of_total``:
    all bytes sent by T over all bytes of the full tests, so big tests weigh more.
    """
    sent = np.asarray(bytes_at_t, dtype=np.float64)
    final = np.asarray(final_bytes, dtype=np.float64)
    if sent.shape != final.shape or sent.size == 0:
        raise ValueError(
            f"need matching, non-empty arrays: {sent.shape}, {final.shape}"
        )
    if (final <= 0).any() or (sent > final).any():
        raise ValueError("bytes sent by T must be at most the final bytes (> 0)")
    return {
        "median_share": float(np.median(sent / final)),
        "share_of_total": float(sent.sum() / final.sum()),
    }
