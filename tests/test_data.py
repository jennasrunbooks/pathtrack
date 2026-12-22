"""data.py: unit conversions, filter re-checks, the ndt7 JSON loader, no pandas."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pathtrack import data
from pathtrack.features import SNAPSHOT_FIELDS

MINI = Path(__file__).parent / "fixtures" / "mini"


def _raw_row(**over) -> dict[str, np.ndarray]:
    row = {k: 0 for k in data.RAW_TO_CANONICAL}
    row.update(over)
    return {k: np.asarray([v]) for k, v in row.items()}


def test_unit_conversions_on_known_values() -> None:
    s = data.convert_raw(
        _raw_row(
            t_us=1_500_000,
            rtt_us=42_500,
            rttvar_us=1_000,
            minrtt_us=20_000,
            bbr_minrtt_us=19_000,
            rwnd_limited_us=250_000,
            sndbuf_limited_us=125_000,
            busy_time_us=1_400_000,
            delivery_rate_Bps=1_250_000,  # 10 Mbps
            bbr_bw_Bps=12_500_000,  # 100 Mbps
            bytes_acked=3_000_000,
            snd_cwnd=64,
            ca_state=3,
        )
    )
    assert list(s) == list(SNAPSHOT_FIELDS)
    expected = {
        "t_s": 1.5,
        "rtt_ms": 42.5,
        "rttvar_ms": 1.0,
        "min_rtt_ms": 20.0,
        "bbr_min_rtt_ms": 19.0,
        "rwnd_limited_s": 0.25,
        "sndbuf_limited_s": 0.125,
        "busy_s": 1.4,
        "delivery_rate_mbps": 10.0,
        "bbr_bw_mbps": 100.0,
        "bytes_acked": 3_000_000.0,
        "cwnd": 64.0,
    }
    for k, v in expected.items():
        assert s[k][0] == pytest.approx(v), k
    assert s["ca_state"].dtype == np.int64 and s["ca_state"][0] == 3


def test_convert_raw_sorts_by_time() -> None:
    raw = {k: np.asarray([2, 1]) for k in data.RAW_TO_CANONICAL}
    raw["t_us"] = np.asarray([2_000_000, 1_000_000])
    raw["bytes_acked"] = np.asarray([200, 100])
    s = data.convert_raw(raw)
    np.testing.assert_array_equal(s["t_s"], [1.0, 2.0])
    np.testing.assert_array_equal(s["bytes_acked"], [100.0, 200.0])


SENTINEL_TEST = "ndt-ls4g6_1791351112_00000000003C7239"


def test_minrtt_sentinel_is_zero_in_convert_raw() -> None:
    raw: dict[str, np.ndarray] = {k: np.zeros(2) for k in data.RAW_TO_CANONICAL}
    raw["t_us"] = np.asarray([100_000, 200_000])
    raw["minrtt_us"] = np.asarray([data.MINRTT_SENTINEL_US, 20_000])
    raw["bbr_minrtt_us"] = np.asarray([data.MINRTT_SENTINEL_US, 19_000])
    s = data.convert_raw(raw)
    np.testing.assert_array_equal(s["min_rtt_ms"], [0.0, 20.0])
    np.testing.assert_array_equal(s["bbr_min_rtt_ms"], [0.0, 19.0])


def test_minrtt_sentinel_is_zero_on_both_paths() -> None:
    """The fixture's real sentinel snapshot (81 ms in) is 0 from Parquet and JSON."""
    raw = pd.read_parquet(MINI / data.SNAPSHOTS_FILE).sort_values(["id", "t_us"])
    first = raw[raw["id"] == SENTINEL_TEST].iloc[0]
    assert first["minrtt_us"] == data.MINRTT_SENTINEL_US
    assert first["bbr_minrtt_us"] == data.MINRTT_SENTINEL_US

    from_parquet = data.snapshots_by_test(data.load_snapshots(MINI))[SENTINEL_TEST]
    ndt7 = json.loads((MINI / "ndt7.json").read_text())[SENTINEL_TEST]
    from_json = data.snapshots_from_ndt7(ndt7)
    for s in (from_parquet, from_json):
        assert s["min_rtt_ms"][0] == 0.0
        assert s["bbr_min_rtt_ms"][0] == 0.0
        assert s["min_rtt_ms"][1] == pytest.approx(85.913)
    for f in ("min_rtt_ms", "bbr_min_rtt_ms"):
        np.testing.assert_array_equal(from_parquet[f], from_json[f])


def test_load_fixture_units_and_checks() -> None:
    tests = data.load_tests(MINI)
    snaps = data.load_snapshots(MINI)
    data.check_snapshots(snaps, tests)
    assert isinstance(tests["date"].iloc[0], date)
    assert str(tests["asn"].dtype) == "Int64"
    assert np.count_nonzero(tests["asn"].isna().to_numpy()) == 3
    assert (tests["final_elapsed_s"].to_numpy() < 20).all()
    assert (snaps["t_s"].to_numpy() <= 3.0).all()
    raw = pd.read_parquet(MINI / data.SNAPSHOTS_FILE).sort_values(["id", "t_us"])
    np.testing.assert_allclose(snaps["rtt_ms"], raw["rtt_us"] / 1000)
    np.testing.assert_allclose(snaps["bbr_bw_mbps"], raw["bbr_bw_Bps"] * 8 / 1e6)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("mean_throughput_mbps", 0.0, "zero or missing targets"),
        ("mean_throughput_mbps", np.nan, "zero or missing targets"),
        ("final_elapsed_s", 5.0, "short tests"),
        ("date", date(2026, 11, 23), "dates outside"),
    ],
)
def test_check_tests_fails_loudly(column, value, message) -> None:
    tests = data.load_tests(MINI)
    bad = tests.copy()
    # Make the first test break one filter (5 s is short unless it hit 240 MB).
    bad["final_bytes_acked"] = 1_000
    bad["final_elapsed_s"] = 10.0
    bad.loc[0, column] = value
    with pytest.raises(data.DataError, match=message):
        data.check_tests(bad)


def test_check_tests_catches_duplicate_ids() -> None:
    tests = data.load_tests(MINI)
    with pytest.raises(data.DataError, match="duplicate ids"):
        data.check_tests(pd.concat([tests, tests.iloc[:1]]))


def test_check_snapshots_fails_loudly() -> None:
    tests = data.load_tests(MINI)
    snaps = data.load_snapshots(MINI)
    late = snaps.copy()
    late.loc[0, "t_s"] = 3.5
    with pytest.raises(data.DataError, match=r"outside \(0, 3\]"):
        data.check_snapshots(late)
    with pytest.raises(data.DataError, match="n_snap_3s"):
        data.check_snapshots(snaps.iloc[1:], tests)


def test_snapshots_by_test_matches_n_snap(tmp_path) -> None:
    tests = data.load_tests(MINI)
    by_id = data.snapshots_by_test(data.load_snapshots(MINI))
    assert set(by_id) == set(tests["id"])
    for tid, n in zip(tests["id"], tests["n_snap_3s"], strict=True):
        assert len(by_id[tid]["t_s"]) == n
        assert (np.diff(by_id[tid]["t_s"]) >= 0).all()


def test_ended_by() -> None:
    tests = pd.DataFrame({"final_elapsed_s": [0.9, 1.0, 1.01, 10.0]})
    np.testing.assert_array_equal(data.ended_by(tests, 1.0), [True, True, False, False])


def _measurement(t_us: int, **tcp) -> dict:
    block = {k: 1 for _, k in data.NDT7_TO_RAW.values()}
    block.update(ElapsedTime=t_us, **tcp)
    return {"TCPInfo": block, "BBRInfo": {"BW": 125_000, "MinRTT": 10_000}}


def test_snapshots_from_ndt7_skips_appinfo_and_sorts() -> None:
    ms = [
        {"AppInfo": {"NumBytes": 10, "ElapsedTime": 5}},
        _measurement(800_000, BytesAcked=2000),
        _measurement(300_000, BytesAcked=1000),
    ]
    s = data.snapshots_from_ndt7(ms)
    np.testing.assert_array_equal(s["t_s"], [0.3, 0.8])
    np.testing.assert_array_equal(s["bytes_acked"], [1000, 2000])
    np.testing.assert_allclose(s["bbr_bw_mbps"], [1.0, 1.0])


def test_snapshots_from_ndt7_minrtt_sentinel_is_zero() -> None:
    m = _measurement(100_000, MinRTT=data.MINRTT_SENTINEL_US, RTT=0)
    m["BBRInfo"]["MinRTT"] = data.MINRTT_SENTINEL_US
    s = data.snapshots_from_ndt7([m, _measurement(200_000, MinRTT=20_000)])
    np.testing.assert_array_equal(s["min_rtt_ms"], [0.0, 20.0])
    np.testing.assert_array_equal(s["bbr_min_rtt_ms"], [0.0, 10.0])


def test_snapshots_from_ndt7_missing_bbr_is_zero_missing_tcp_raises() -> None:
    m = _measurement(500_000)
    del m["BBRInfo"]
    s = data.snapshots_from_ndt7([m])
    assert s["bbr_bw_mbps"][0] == 0.0
    bad = _measurement(500_000)
    del bad["TCPInfo"]["RTT"]
    with pytest.raises(ValueError, match="TCPInfo.RTT"):
        data.snapshots_from_ndt7([bad])


def test_import_data_does_not_load_pandas() -> None:
    """predict.py imports pathtrack.data; the service image has no pandas."""
    code = (
        "import sys, pathtrack.data, pathtrack.features, pathtrack.evaluation; "
        "bad = {'pandas', 'torch', 'sklearn', 'xgboost'} & set(sys.modules); "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_bytes_sent_uses_the_last_snapshot_at_or_before_t() -> None:
    tests = data.load_tests(MINI, check=False)
    snaps = data.snapshots_by_test(data.load_snapshots(MINI, check=False))
    table = data.features_table(tests, snaps, 2.0)
    by_t, final = data.bytes_sent(table, tests, snaps)
    assert len(by_t) == len(final) == len(table.ids) > 0
    finals = dict(zip(tests["id"], tests["final_bytes_acked"], strict=True))
    for test_id, sent, total in zip(table.ids, by_t, final, strict=True):
        s = snaps[test_id]
        assert sent == s["bytes_acked"][s["t_s"] <= 2.0].max()
        assert total == finals[test_id]


def test_bytes_at_exactly_t_interpolates_to_the_next_snapshot_or_the_end() -> None:
    """A straight line to the next snapshot, or to the end of the test."""

    def snaps(t_s: list[float], acked: list[float]) -> dict[str, np.ndarray]:
        zeros = {f: np.zeros(len(t_s)) for f in SNAPSHOT_FIELDS}
        return zeros | {"t_s": np.array(t_s), "bytes_acked": np.array(acked)}

    tests = pd.DataFrame(
        {
            "id": ["between", "on_t", "no_later"],
            "final_elapsed_s": [10.0, 10.0, 10.0],
            "final_bytes_acked": [9_000, 9_000, 9_000],
        }
    )
    by_id = {
        "between": snaps([0.4, 1.8, 2.6], [100, 1_000, 5_000]),
        "on_t": snaps([0.5, 2.0, 2.5], [100, 1_000, 5_000]),
        "no_later": snaps([0.5, 1.0], [100, 1_000]),
    }
    # Not in the tests' order, so the end of each test must be looked up by id.
    table = data.FeatureTable(T=2.0, ids=["no_later", "between", "on_t"])
    got = data.bytes_at_exactly_t(table, tests, by_id)
    # 1,000 + 1/9 of 8,000; 1,000 + 0.2/0.8 of 4,000; the snapshot itself.
    assert got == pytest.approx([1_000 + 8_000 / 9, 2_000, 1_000])


def test_bytes_at_exactly_t_is_between_bytes_sent_and_the_full_test() -> None:
    tests = data.load_tests(MINI, check=False)
    snaps = data.snapshots_by_test(data.load_snapshots(MINI, check=False))
    for T in (1.0, 2.0, 3.0):
        table = data.features_table(tests, snaps, T)
        last, final = data.bytes_sent(table, tests, snaps)
        at_t = data.bytes_at_exactly_t(table, tests, snaps)
        assert len(at_t) == len(table.ids) > 0
        assert (last <= at_t).all() and (at_t <= final).all()
