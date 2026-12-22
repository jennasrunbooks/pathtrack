"""evaluation.py: no leakage between splits, stable ASN hold-out, metrics."""

from __future__ import annotations

import hashlib
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pathtrack import data
from pathtrack import evaluation as ev

ROOT = Path(__file__).resolve().parents[1]
MINI = Path(__file__).parent / "fixtures" / "mini"


def _synthetic_tests(n: int = 4000) -> pd.DataFrame:
    """Tests spread over the 28-day window and 500 ASNs, plus some null ASNs."""
    rng = np.random.default_rng(42)
    start = date(2026, 10, 26)
    asn = pd.array(rng.integers(1, 500, n), dtype="Int64")
    asn[:20] = pd.NA
    return pd.DataFrame(
        {
            "id": [f"t{i}" for i in range(n)],
            "date": [start + timedelta(days=int(d)) for d in rng.integers(0, 28, n)],
            "asn": asn,
            "mean_throughput_mbps": rng.uniform(1, 500, n),
        }
    )


def _assert_no_leakage(sets: dict[str, pd.DataFrame], n_total: int) -> None:
    ex_largest = sets["asn_holdout_ex_largest"]
    assert set(ex_largest["id"]) <= set(sets["asn_holdout"]["id"])
    sets = {k: v for k, v in sets.items() if k in ev.SPLIT_NAMES}
    assert set(sets) == set(ev.SPLIT_NAMES)
    # Every test in exactly one set.
    ids = [set(df["id"]) for df in sets.values()]
    assert sum(len(s) for s in ids) == n_total
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            assert not a & b
    # No held-out network in train, validation or test (null ASN is one network).
    held = sets["asn_holdout"]["asn"]
    held_keys = set(held.dropna())
    held_null = bool(held.isna().any())
    for name in ("train", "validation", "test"):
        asn = sets[name]["asn"]
        assert not set(asn.dropna()) & held_keys, name
        assert not (held_null and asn.isna().to_numpy().any()), name
        assert all(not ev.is_holdout_asn(a) for a in asn), name
        lo, hi = ev.SPLIT_DATES[name]
        assert sets[name]["date"].between(lo, hi).all(), name


def test_no_leakage_between_splits_synthetic() -> None:
    tests = _synthetic_tests()
    sets = ev.split(tests)
    _assert_no_leakage(sets, len(tests))
    # Null ASNs are one network: all held out, or none.
    null_held = np.count_nonzero(sets["asn_holdout"]["asn"].isna().to_numpy())
    assert null_held in (0, 20)


def test_no_leakage_between_splits_committed_data() -> None:
    """The real split of the committed Parquet (no network, no data/raw)."""
    tests = data.load_tests()
    sets = ev.split(tests)
    _assert_no_leakage(sets, len(tests))
    s = ev.holdout_summary(sets["asn_holdout"])
    assert 0.05 < s.n_tests / len(tests) < 0.15
    assert s.n_asns > 0


def test_holdout_hash_is_stable() -> None:
    """Pinned buckets: a change to the hash would silently move the hold-out."""
    assert ev.asn_bucket(7922) == ev.asn_bucket(np.int64(7922))
    assert ev.asn_bucket(7922.0) == ev.asn_bucket(7922)
    assert ev.asn_bucket(None) == ev.asn_bucket(pd.NA) == ev.asn_bucket(float("nan"))
    pinned = {a: ev.asn_bucket(a) for a in (7922, 3320, 9829, 13335, None)}
    assert pinned == {7922: 1, 3320: 20, 9829: 63, 13335: 91, None: 58}
    # The documented rule, computed independently: SHA-256 of the decimal string.
    for asn, key in [(7922, "7922"), (13335, "13335"), (None, "none")]:
        digest = hashlib.sha256(key.encode()).hexdigest()
        assert int(digest, 16) % 100 == pinned[asn]


def test_holdout_is_about_ten_percent_of_asns() -> None:
    share = np.mean([ev.is_holdout_asn(a) for a in range(1, 20001)])
    assert 0.09 < share < 0.11


def test_asn_must_be_integer_or_missing() -> None:
    with pytest.raises(TypeError):
        ev.asn_bucket("AS7922")


def test_time_split_rejects_dates_outside_window() -> None:
    tests = _synthetic_tests(10)
    tests.loc[0, "date"] = date(2026, 11, 23)
    with pytest.raises(ValueError, match="outside the split window"):
        ev.time_split(tests)


def test_split_boundaries() -> None:
    tests = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "date": [
                date(2026, 11, 8),
                date(2026, 11, 9),
                date(2026, 11, 15),
                date(2026, 11, 16),
            ],
        }
    )
    sets = ev.time_split(tests)
    assert list(sets["train"]["id"]) == ["a"]
    assert list(sets["validation"]["id"]) == ["b", "c"]
    assert list(sets["test"]["id"]) == ["d"]


def test_holdout_summary_largest_asn() -> None:
    held = pd.DataFrame({"asn": pd.array([5, 5, 5, 7, pd.NA], dtype="Int64")})
    s = ev.holdout_summary(held)
    assert (s.n_tests, s.n_asns, s.n_null_asn_tests) == (5, 2, 1)
    assert (s.largest_asn, s.largest_asn_tests) == (5, 3)
    assert s.largest_asn_share == pytest.approx(0.6)


def test_without_largest_asn() -> None:
    held = pd.DataFrame(
        {
            "id": list("abcdef"),
            "asn": pd.array([5, 5, 5, 7, pd.NA, 9], dtype="Int64"),
        }
    )
    out = ev.without_largest_asn(held)
    assert list(out["id"]) == ["d", "e", "f"]  # null ASN kept
    empty = pd.DataFrame({"id": ["x"], "asn": pd.array([pd.NA], dtype="Int64")})
    assert list(ev.without_largest_asn(empty)["id"]) == ["x"]


def test_committed_holdout_without_largest_asn() -> None:
    sets = ev.split(data.load_tests())
    held, ex = sets["asn_holdout"], sets["asn_holdout_ex_largest"]
    largest = ev.holdout_summary(held).largest_asn
    assert largest is not None
    assert largest not in set(ex["asn"].dropna())
    removed = len(held) - len(ex)
    assert removed == ev.holdout_summary(held).largest_asn_tests


def test_metrics_known_values() -> None:
    y = [100.0, 100.0, 100.0, 100.0]
    p = [110.0, 80.0, 100.0, 200.0]  # rel errors 0.1, 0.2, 0, 1.0
    m = ev.metrics(y, p)
    assert m.n == 4
    assert m.mdre == pytest.approx(0.15)
    assert m.within_15 == pytest.approx(0.5)
    assert m.p90_re == pytest.approx(np.quantile([0.1, 0.2, 0.0, 1.0], 0.9))
    expected_mae = np.mean(np.abs(np.log(p) - np.log(y)))
    assert m.mae_log == pytest.approx(expected_mae)


def test_metrics_reject_bad_inputs() -> None:
    with pytest.raises(ValueError):
        ev.metrics([0.0], [1.0])
    with pytest.raises(ValueError):
        ev.metrics([1.0], [0.0])
    with pytest.raises(ValueError):
        ev.metrics([1.0, 2.0], [1.0])


def test_report_by_t_includes_exclusions() -> None:
    counts = ev.ExclusionCounts(n_total=10, n_test_over=1, n_too_few=2)
    rows = ev.report_by_t(
        {
            2.0: ([10.0] * 7, [10.0] * 7, counts),
            1.0: ([10.0] * 7, [12.0] * 7, counts),
        }
    )
    assert [r["T"] for r in rows] == [1.0, 2.0]
    assert rows[0]["mdre"] == pytest.approx(0.2)
    assert rows[0]["share_test_over"] == pytest.approx(0.1)
    assert rows[0]["share_too_few"] == pytest.approx(0.2)
    assert rows[0]["share_excluded"] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="kept"):
        ev.report_by_t({1.0: ([1.0], [1.0], counts)})


def test_feature_table_feeds_report(tmp_path) -> None:
    tests = data.load_tests(MINI)
    by_id = data.snapshots_by_test(data.load_snapshots(MINI))
    table = data.features_table(tests, by_id, 1.0)
    rows = ev.report_by_t({1.0: (table.y_mbps, table.y_mbps, table.exclusions)})
    assert rows[0]["n"] == len(table.ids) and rows[0]["mdre"] == 0.0


def test_no_random_splits_in_source() -> None:
    pattern = re.compile(r"train_test_split|KFold|ShuffleSplit|\.sample\(")
    for path in (ROOT / "src" / "pathtrack").glob("*.py"):
        assert not pattern.search(path.read_text()), path.name


# --- Early stopping -----------------------------------------------------------


def test_date_folds_keep_each_date_in_one_fold():
    days = [date(2026, 10, 26) + timedelta(days=i) for i in range(14)]
    dates = [d for d in reversed(days) for _ in range(3)]
    folds = ev.date_folds(dates, 5)
    by_day = {
        d: {int(f) for f, x in zip(folds, dates, strict=True) if x == d} for d in days
    }
    assert all(len(s) == 1 for s in by_day.values())
    # Consecutive blocks: the fold number never decreases with the date.
    assert [min(by_day[d]) for d in days] == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3 + [
        4
    ] * 2


def test_date_folds_need_enough_dates():
    with pytest.raises(ValueError, match="distinct dates"):
        ev.date_folds([date(2026, 10, 26)] * 10, 2)


NAN = float("nan")
# Four tests, T = 1, 2, 3 s: stops at 1 s; excluded at 1 s, stops at 2 s;
# never confident; stops at 3 s.
P_WITHIN = [[0.9, 0.9, 0.9], [NAN, 0.7, 0.9], [0.1, 0.2, 0.3], [0.2, 0.4, 0.6]]
REL_ERR = [[0.10, 0.05, 0.01], [NAN, 0.40, 0.01], [0.9, 0.9, 0.9], [0.5, 0.5, 0.12]]
SENT = [[10, 20, 30], [NAN, 50, 60], [1, 2, 3], [10, 20, 40]]
FULL = [100, 200, 400, 100]


def test_early_stop_takes_the_first_confident_t():
    m = ev.early_stop_metrics(P_WITHIN, REL_ERR, SENT, FULL, 0.6)
    assert m.n == 4
    assert m.stopped == 0.75
    assert m.bytes_saved == pytest.approx(1 - (10 + 50 + 400 + 40) / 800)
    assert m.bytes_saved_mean == pytest.approx((0.9 + 0.75 + 0 + 0.6) / 4)
    assert m.over_15 == pytest.approx(1 / 3)  # of the stopped tests only
    assert m.mdre == pytest.approx(0.11)  # median of 0, 0.10, 0.12, 0.40
    assert m.mdre_stopped == pytest.approx(0.12)


def test_early_stop_nothing_stops():
    m = ev.early_stop_metrics(P_WITHIN, REL_ERR, SENT, FULL, 0.95)
    assert (m.stopped, m.bytes_saved, m.mdre) == (0, 0, 0)
    assert np.isnan(m.over_15) and np.isnan(m.mdre_stopped)


def test_early_stop_rejects_a_stop_without_an_error():
    err = [[NAN, 0.1, 0.1], *REL_ERR[1:]]
    with pytest.raises(ValueError, match="no error"):
        ev.early_stop_metrics(P_WITHIN, err, SENT, FULL, 0.6)


def test_throughput_buckets_include_their_lower_edge() -> None:
    got = ev.throughput_buckets([0.5, 9.99, 10, 99.9, 100, 499, 500, 2000])
    assert got == [b for b in ("<10", "10-100", "100-500", ">500") for _ in range(2)]


def test_report_by_group() -> None:
    y = [10.0, 10.0, 100.0, 50.0]
    p = [11.0, 13.0, 50.0, 50.0]
    rows = ev.report_by_group(y, p, ["US", "US", "DE", None], ["DE", "US", "FR"])
    assert [(r["group"], r["n"]) for r in rows] == [("DE", 1), ("US", 2)]
    assert [r["mdre"] for r in rows] == pytest.approx([0.5, 0.2])
    with pytest.raises(ValueError):
        ev.report_by_group(y, p, ["US"], ["US"])


def test_bytes_share() -> None:
    # Shares 10%, 20%, 50%: median 20%; 1 + 2 + 50 of 120 bytes in total.
    got = ev.bytes_share([1, 2, 50], [10, 10, 100])
    assert got == pytest.approx({"median_share": 0.2, "share_of_total": 53 / 120})
    with pytest.raises(ValueError):
        ev.bytes_share([11], [10])
    with pytest.raises(ValueError):
        ev.bytes_share([], [])
