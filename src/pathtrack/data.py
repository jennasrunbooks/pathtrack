"""Load the committed Parquet, convert units once, re-check the filters.

M-Lab mixes units: ``TCPInfo`` times and RTTs are µs, ``a.MinRTT`` is ms, and
``BBRInfo.BW`` and ``DeliveryRate`` are bytes/s. :func:`convert_raw` converts them,
in this one place, to seconds, ms and Mbps (bytes and packets stay as they are).
It also sets the ``MinRTT`` sentinel (2³² − 1 µs, "no RTT sample yet") to 0, the
same "missing" convention as BBR's bandwidth (spec §3.4, decision of Dec 15).
Both inputs go through it:

- the Parquet (:func:`load_snapshots`, then :func:`snapshots_by_test`), for
  training and evaluation;
- ndt7 JSON measurements (:func:`snapshots_from_ndt7`), what the API receives.

So serving and training share one :data:`~pathtrack.features.Snapshots`
representation, and the feature parity test checks they agree.

pandas is imported inside the functions that need it, not at module level: the
service image has no pandas, and ``predict.py`` imports :func:`snapshots_from_ndt7`
from here. A test checks that ``import pathtrack.data`` doesn't load pandas.

Filters (spec §3.4) are applied in ``sql/extract.sql``; :func:`check_tests` and
:func:`check_snapshots` re-check every row and raise :class:`DataError` if one
breaks them. The per-T exclusions (fewer than 2 snapshots, test already over)
are counted by :func:`features_table`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pathtrack.evaluation import ExclusionCounts
from pathtrack.features import (
    SNAPSHOT_FIELDS,
    Excluded,
    Features,
    Snapshots,
    cut_at,
    features_at,
)

if TYPE_CHECKING:
    import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TESTS_FILE = "pathtrack_tests.parquet"
SNAPSHOTS_FILE = "pathtrack_snapshots.parquet"

US_PER_S = 1_000_000.0
US_PER_MS = 1_000.0
BITS_PER_BYTE = 8.0
BITS_PER_MBIT = 1e6  # bytes/s * 8 / 1e6 = Mbps

# The kernel reports MinRTT as 2^32 - 1 µs before its first RTT sample (spec §3.4).
MINRTT_SENTINEL_US = 4_294_967_295
SENTINEL_COLUMNS = ("minrtt_us", "bbr_minrtt_us")

# Spec §3.4 filters, as in sql/extract.sql.
FULL_LENGTH_S = (9.0, 15.5)
EARLY_EXIT_BYTES = 240_000_000
SNAPSHOT_CUT_S = 3.0
WINDOW = (date(2026, 10, 26), date(2026, 11, 22))

# Raw column (Parquet name, M-Lab units) → (canonical name, multiplier, divisor).
# The canonical value is raw * multiplier / divisor; dividing (not multiplying by
# a reciprocal) keeps 800,000 µs exactly 0.8 s.
RAW_TO_CANONICAL: dict[str, tuple[str, float, float]] = {
    "t_us": ("t_s", 1.0, US_PER_S),
    "bytes_acked": ("bytes_acked", 1.0, 1.0),
    "rtt_us": ("rtt_ms", 1.0, US_PER_MS),
    "rttvar_us": ("rttvar_ms", 1.0, US_PER_MS),
    "minrtt_us": ("min_rtt_ms", 1.0, US_PER_MS),
    "snd_cwnd": ("cwnd", 1.0, 1.0),
    "total_retrans": ("total_retrans", 1.0, 1.0),
    "bytes_retrans": ("bytes_retrans", 1.0, 1.0),
    "ca_state": ("ca_state", 1.0, 1.0),
    "rwnd_limited_us": ("rwnd_limited_s", 1.0, US_PER_S),
    "sndbuf_limited_us": ("sndbuf_limited_s", 1.0, US_PER_S),
    "busy_time_us": ("busy_s", 1.0, US_PER_S),
    "delivery_rate_Bps": ("delivery_rate_mbps", BITS_PER_BYTE, BITS_PER_MBIT),
    "bbr_bw_Bps": ("bbr_bw_mbps", BITS_PER_BYTE, BITS_PER_MBIT),
    "bbr_minrtt_us": ("bbr_min_rtt_ms", 1.0, US_PER_MS),
}
assert [c for c, _, _ in RAW_TO_CANONICAL.values()] == list(SNAPSHOT_FIELDS)

# ndt7 measurement JSON (block, key) → raw column. Same units as the Parquet,
# because both come from the server's TCP_INFO and BBR_INFO.
NDT7_TO_RAW: dict[str, tuple[str, str]] = {
    "t_us": ("TCPInfo", "ElapsedTime"),
    "bytes_acked": ("TCPInfo", "BytesAcked"),
    "rtt_us": ("TCPInfo", "RTT"),
    "rttvar_us": ("TCPInfo", "RTTVar"),
    "minrtt_us": ("TCPInfo", "MinRTT"),
    "snd_cwnd": ("TCPInfo", "SndCwnd"),
    "total_retrans": ("TCPInfo", "TotalRetrans"),
    "bytes_retrans": ("TCPInfo", "BytesRetrans"),
    "ca_state": ("TCPInfo", "CAState"),
    "rwnd_limited_us": ("TCPInfo", "RWndLimited"),
    "sndbuf_limited_us": ("TCPInfo", "SndBufLimited"),
    "busy_time_us": ("TCPInfo", "BusyTime"),
    "delivery_rate_Bps": ("TCPInfo", "DeliveryRate"),
    "bbr_bw_Bps": ("BBRInfo", "BW"),
    "bbr_minrtt_us": ("BBRInfo", "MinRTT"),
}


class DataError(ValueError):
    """A committed file breaks a filter or invariant the extract guarantees."""


def _convert_columns(raw: Mapping[str, Any]) -> Snapshots:
    missing = [k for k in RAW_TO_CANONICAL if k not in raw]
    if missing:
        raise KeyError(f"raw snapshot columns missing: {missing}")
    out: Snapshots = {}
    for raw_name, (name, mul, div) in RAW_TO_CANONICAL.items():
        values = np.asarray(raw[raw_name])
        if raw_name in SENTINEL_COLUMNS:
            values = np.where(values == MINRTT_SENTINEL_US, 0, values)
        if name == "ca_state":
            out[name] = values.astype(np.int64)
        else:
            out[name] = values.astype(np.float64) * mul / div
    return out


def convert_raw(raw: Mapping[str, Any]) -> Snapshots:
    """Canonical :data:`Snapshots` for one test from raw columns in M-Lab units.

    ``raw`` maps every key of :data:`RAW_TO_CANONICAL` (the Parquet column names:
    µs, bytes/s, bytes, packets) to a 1-D array. Returns seconds, ms and Mbps,
    float64 except ``ca_state`` (int64), sorted by time (stable sort). A
    ``MinRTT`` of :data:`MINRTT_SENTINEL_US` (either block) becomes 0 ms.
    """
    conv = _convert_columns(raw)
    order = np.argsort(conv["t_s"], kind="stable")
    return {k: v[order] for k, v in conv.items()}


def snapshots_from_ndt7(measurements: Iterable[Mapping[str, Any]]) -> Snapshots:
    """Snapshots from ndt7 server measurements (the JSON the API receives).

    Each measurement is a dict with a ``TCPInfo`` block (``ElapsedTime`` in µs,
    plus the fields in :data:`NDT7_TO_RAW`) and a ``BBRInfo`` block (``BW`` in
    bytes/s, ``MinRTT`` in µs). Measurements without ``TCPInfo`` (client-side
    ``AppInfo`` messages) are skipped. A missing ``BBRInfo`` counts as 0, which
    is how the archive records "no BBR estimate yet". Raises ``ValueError`` if a
    ``TCPInfo`` field is missing.
    """
    cols: dict[str, list[float]] = {k: [] for k in NDT7_TO_RAW}
    for m in measurements:
        tcp = m.get("TCPInfo")
        if not tcp:
            continue
        bbr = m.get("BBRInfo") or {}
        for raw_name, (block, key) in NDT7_TO_RAW.items():
            src = tcp if block == "TCPInfo" else bbr
            if key not in src:
                if block == "BBRInfo":
                    cols[raw_name].append(0)
                    continue
                raise ValueError(f"ndt7 measurement has no TCPInfo.{key}")
            cols[raw_name].append(src[key])
    return convert_raw({k: np.asarray(v, dtype=np.int64) for k, v in cols.items()})


def _path(data_dir: Path | None, name: str) -> Path:
    return (data_dir or DATA_DIR) / name


def load_tests(data_dir: Path | None = None, check: bool = True) -> pd.DataFrame:
    """One row per test, from ``pathtrack_tests.parquet``, in canonical units.

    Columns: ``id``, ``date`` (``datetime.date``), ``mean_throughput_mbps``
    (target, Mbps), ``asn`` (nullable ``Int64``), ``country`` (str or missing),
    ``final_elapsed_s`` (s) and ``final_bytes_acked`` (bytes), both for the
    filters only, and the EDA-only end-of-test fields ``a_min_rtt_ms`` (ms),
    ``a_loss_rate`` (fraction), ``n_meas`` and ``n_snap_3s``. End-of-test fields
    must never be model inputs. Raises :class:`DataError` if ``check`` finds a
    row breaking the spec §3.4 filters.
    """
    import pandas as pd

    df = pd.read_parquet(_path(data_dir, TESTS_FILE))
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["asn"] = df["asn"].astype("Int64")
    df["final_elapsed_s"] = df.pop("final_elapsed_us") / US_PER_S
    if check:
        check_tests(df)
    return df.reset_index(drop=True)


def load_snapshots(data_dir: Path | None = None, check: bool = True) -> pd.DataFrame:
    """One row per snapshot, from ``pathtrack_snapshots.parquet``.

    Columns: ``id`` plus :data:`~pathtrack.features.SNAPSHOT_FIELDS`, in canonical
    units (s, ms, Mbps, bytes, packets), sorted by ``id`` then ``t_s``. Raises
    :class:`DataError` if ``check`` finds a null, a snapshot after 3 s, or a
    non-positive time.
    """
    import pandas as pd

    raw = pd.read_parquet(_path(data_dir, SNAPSHOTS_FILE))
    if check and _count(raw.isna().to_numpy().any(axis=1)):
        raise DataError("snapshots: null values")
    conv = _convert_columns({c: raw[c].to_numpy() for c in RAW_TO_CANONICAL})
    df = pd.DataFrame({"id": raw["id"].to_numpy(), **conv})
    df = df.sort_values(["id", "t_s"], kind="stable").reset_index(drop=True)
    if check:
        check_snapshots(df)
    return df


def _count(mask: Any) -> int:
    """Number of True values in a boolean Series or array."""
    return int(np.count_nonzero(np.asarray(mask, dtype=bool)))


def check_tests(tests: pd.DataFrame) -> None:
    """Raise :class:`DataError` if any test breaks the spec §3.4 filters.

    Checks: unique ids; date in the Oct 26–Nov 22 window; target present and
    > 0; full-length (final time 9–15.5 s) or early exit (final bytes ≥ 240 MB).
    """
    d = tests["date"]
    y = tests["mean_throughput_mbps"]
    full = tests["final_elapsed_s"].between(*FULL_LENGTH_S)
    early = tests["final_bytes_acked"] >= EARLY_EXIT_BYTES
    checks = {
        "duplicate ids": _count(tests["id"].duplicated()),
        f"dates outside {WINDOW[0]}..{WINDOW[1]}": _count(
            (d < WINDOW[0]) | (d > WINDOW[1])
        ),
        "zero or missing targets": _count(y.isna() | (y <= 0)),
        "short tests that aren't early exits": _count(~(full | early)),
    }
    problems = [f"{n} {what}" for what, n in checks.items() if n]
    if problems:
        raise DataError("tests break the §3.4 filters: " + "; ".join(problems))


def check_snapshots(snaps: pd.DataFrame, tests: pd.DataFrame | None = None) -> None:
    """Raise :class:`DataError` if snapshots break the extract's invariants.

    Checks: no nulls; every time in (0, 3] s; with ``tests``, every snapshot
    belongs to a test and each test's count equals its ``n_snap_3s``.
    """
    t = snaps["t_s"]
    checks = {
        "null values": _count(snaps.isna().to_numpy().any(axis=1)),
        "times outside (0, 3] s": _count((t <= 0) | (t > SNAPSHOT_CUT_S)),
    }
    if tests is not None:
        checks["snapshots without a test"] = _count(~snaps["id"].isin(tests["id"]))
        counts = snaps.groupby("id").size().reindex(tests["id"], fill_value=0)
        checks["tests whose snapshot count isn't n_snap_3s"] = _count(
            counts.to_numpy() != tests["n_snap_3s"].to_numpy()
        )
    problems = [f"{n} {what}" for what, n in checks.items() if n]
    if problems:
        raise DataError("snapshots: " + "; ".join(problems))


def snapshots_by_test(snaps: pd.DataFrame) -> dict[str, Snapshots]:
    """Split the snapshot table (from :func:`load_snapshots`) into one
    :data:`~pathtrack.features.Snapshots` per test id, each sorted by ``t_s``.
    """
    snaps = snaps.sort_values(["id", "t_s"], kind="stable")
    ids = snaps["id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    bounds = np.r_[starts, len(ids)]
    arrays = {f: snaps[f].to_numpy() for f in SNAPSHOT_FIELDS}
    return {
        str(ids[a]): {f: arrays[f][a:b] for f in SNAPSHOT_FIELDS}
        for a, b in zip(bounds[:-1], bounds[1:], strict=True)
    }


def ended_by(tests: pd.DataFrame, T: float) -> np.ndarray:
    """Boolean mask: the test had already ended at T seconds (final time ≤ T).

    These tests are excluded at that T: there's nothing left to predict. Uses
    ``final_elapsed_s`` for this mask only; it is never a feature.
    """
    return (tests["final_elapsed_s"] <= T).to_numpy()


@dataclass
class FeatureTable:
    """The kept rows of one split at one T, plus the exclusion counts.

    ``ids``, ``rows``, ``countries`` and ``y_mbps`` are aligned. ``n_test_over``
    and ``n_too_few`` count the excluded tests (a test already over is counted
    there, not as too few).
    """

    T: float
    ids: list[str] = field(default_factory=list)
    rows: list[Features] = field(default_factory=list)
    countries: list[str | None] = field(default_factory=list)
    y_mbps: list[float] = field(default_factory=list)
    n_total: int = 0
    n_test_over: int = 0
    n_too_few: int = 0

    @property
    def exclusions(self) -> ExclusionCounts:
        """The counts in the form ``evaluation.report_by_t`` takes."""
        return ExclusionCounts(self.n_total, self.n_test_over, self.n_too_few)


def features_table(
    tests: pd.DataFrame, snaps_by_id: Mapping[str, Snapshots], T: float
) -> FeatureTable:
    """Features at T for every test in ``tests``, with the per-T exclusions.

    ``tests`` comes from :func:`load_tests` (any split); ``snaps_by_id`` from
    :func:`snapshots_by_test`. Tests already over at T are excluded first, then
    tests with fewer than 2 snapshots at or before T.
    """
    over = ended_by(tests, T)
    table = FeatureTable(T=float(T), n_total=len(tests))
    empty = _empty_snapshots()
    for i, (tid, country, y) in enumerate(
        zip(
            tests["id"].to_numpy(),
            tests["country"].to_numpy(),
            tests["mean_throughput_mbps"].to_numpy(),
            strict=True,
        )
    ):
        if over[i]:
            table.n_test_over += 1
            continue
        result = features_at(snaps_by_id.get(str(tid), empty), T)
        if isinstance(result, Excluded):
            table.n_too_few += 1
            continue
        table.ids.append(str(tid))
        table.rows.append(result)
        table.countries.append(_country(country))
        table.y_mbps.append(float(y))
    return table


def bytes_sent(
    table: FeatureTable, tests: pd.DataFrame, snaps_by_id: Mapping[str, Snapshots]
) -> tuple[np.ndarray, np.ndarray]:
    """``(bytes by T, final bytes)`` for each test kept in ``table``, aligned.

    ``tests`` is the split ``table`` was built from. Bytes by T are the
    ``bytes_acked`` of the last snapshot at or before T, so up to one snapshot gap
    of traffic just before T isn't counted. For reporting only, never a feature.
    """
    by_t = [
        float(cut_at(snaps_by_id[test_id], table.T)["bytes_acked"][-1])
        for test_id in table.ids
    ]
    final = tests.set_index("id")["final_bytes_acked"].loc[table.ids]
    return np.asarray(by_t), final.to_numpy(dtype=np.float64)


def bytes_at_exactly_t(
    table: FeatureTable, tests: pd.DataFrame, snaps_by_id: Mapping[str, Snapshots]
) -> np.ndarray:
    """Estimated bytes acknowledged at exactly T, per test kept in ``table``.

    A straight line in time from the last snapshot at or before T to the next
    snapshot, or to the end of the test (``final_elapsed_s``,
    ``final_bytes_acked``) where the data has no later one. That is always the
    case at T = 3 s, because the data stops there. :func:`bytes_sent` counts only
    up to the last snapshot, so it understates what a stop at T sends.

    It reads past T: for reporting only, never a feature.
    """
    ends = tests.set_index("id")[["final_elapsed_s", "final_bytes_acked"]]
    ends = ends.loc[table.ids].to_numpy(dtype=np.float64)
    estimates = []
    for test_id, (end_s, end_bytes) in zip(table.ids, ends, strict=True):
        t, acked = (snaps_by_id[test_id][k] for k in ("t_s", "bytes_acked"))
        i = int(np.searchsorted(t, table.T, side="right"))  # first snapshot after T
        next_s, next_bytes = (t[i], acked[i]) if i < len(t) else (end_s, end_bytes)
        part = (table.T - t[i - 1]) / (next_s - t[i - 1])
        estimates.append(acked[i - 1] + part * (next_bytes - acked[i - 1]))
    return np.asarray(estimates, dtype=np.float64)


def _country(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _empty_snapshots() -> Snapshots:
    return {f: np.zeros(0) for f in SNAPSHOT_FIELDS}


def countries_of(tests: pd.DataFrame) -> list[str | None]:
    """Country code per test (``None`` where missing), for ``fit_feature_spec``."""
    return [_country(c) for c in tests["country"].to_numpy()]
