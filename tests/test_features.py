"""features.py: nothing past T, exclusions, known values, parity, NumPy-only imports."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pathtrack import data
from pathtrack import features as F

MINI = Path(__file__).parent / "fixtures" / "mini"
FEATURES_PY = Path(F.__file__)


@pytest.fixture(scope="module")
def mini_tests():
    return data.load_tests(MINI)


@pytest.fixture(scope="module")
def mini_snaps() -> dict[str, F.Snapshots]:
    snaps = data.load_snapshots(MINI)
    return data.snapshots_by_test(snaps)


@pytest.fixture(scope="module")
def mini_ndt7() -> dict[str, list[dict]]:
    return json.loads((MINI / "ndt7.json").read_text())


def _snaps(t_s, bytes_acked, **over) -> F.Snapshots:
    """Hand-made snapshots in canonical units, with neutral defaults."""
    n = len(t_s)
    base: F.Snapshots = {f: np.zeros(n) for f in F.SNAPSHOT_FIELDS}
    base.update(
        t_s=np.asarray(t_s, float),
        bytes_acked=np.asarray(bytes_acked, float),
        rtt_ms=np.full(n, 40.0),
        rttvar_ms=np.full(n, 5.0),
        min_rtt_ms=np.full(n, 20.0),
        cwnd=np.full(n, 10.0),
        ca_state=np.zeros(n, dtype=np.int64),
    )
    base.update({k: np.asarray(v) for k, v in over.items()})
    return base


# --- Nothing past T ------------------------------------------------------------


def _perturb_after(snaps: F.Snapshots, T: float, rng: np.random.Generator):
    """Scramble every value after T and append more snapshots after T."""
    out = {k: np.array(v, copy=True) for k, v in snaps.items()}
    after = out["t_s"] > T
    for k, v in out.items():
        if k == "t_s":
            continue
        if k == "ca_state":
            v[after] = rng.integers(0, 5, after.sum())
        else:
            v[after] = rng.uniform(0, 1e9, after.sum())
    extra_t = np.sort(rng.uniform(T + 1e-3, T + 5, 4))
    for k in out:
        if k == "t_s":
            add = extra_t
        elif k == "ca_state":
            add = rng.integers(0, 5, 4)
        else:
            add = rng.uniform(0, 1e9, 4)
        out[k] = np.concatenate([out[k], add])
    return out


@pytest.mark.parametrize("T", F.T_VALUES)
def test_nothing_past_t(T: float, mini_snaps) -> None:
    """Changing every snapshot after T leaves the features at T unchanged."""
    rng = np.random.default_rng(42)
    compared = 0
    for snaps in mini_snaps.values():
        before = F.features_at(snaps, T)
        after = F.features_at(_perturb_after(snaps, T, rng), T)
        if isinstance(before, F.Excluded):
            assert after == before
            continue
        assert isinstance(after, F.Features)
        np.testing.assert_array_equal(before.sequence, after.sequence)
        np.testing.assert_array_equal(before.aggregate, after.aggregate)
        compared += 1
    assert compared >= 5


@pytest.mark.parametrize("T", F.T_VALUES)
def test_cut_at_keeps_only_up_to_t(T: float, mini_snaps) -> None:
    for snaps in mini_snaps.values():
        cut = F.cut_at(snaps, T)
        assert (cut["t_s"] <= T).all()
        assert len(cut["t_s"]) == int((snaps["t_s"] <= T).sum())


@pytest.mark.parametrize("T", F.T_VALUES)
def test_tests_already_over_are_excluded(T: float, mini_tests, mini_snaps) -> None:
    """A test whose final time is ≤ T is excluded and counted as 'test over'."""
    table = data.features_table(mini_tests, mini_snaps, T)
    over = data.ended_by(mini_tests, T)
    assert table.n_test_over == int(over.sum())
    over_ids = set(mini_tests["id"][over])
    assert not over_ids & set(table.ids)
    assert table.n_total == len(mini_tests)
    assert len(table.ids) + table.n_test_over + table.n_too_few == table.n_total
    # The fixture has an early exit over by 1 s and one over between 2 and 3 s.
    assert table.n_test_over == {1.0: 1, 2.0: 1, 3.0: 2}[T]


# --- Exclusion and known values --------------------------------------------------


def test_fewer_than_two_snapshots_is_excluded() -> None:
    snaps = _snaps([0.5, 1.5], [1000, 2000])
    out = F.features_at(snaps, 1.0)
    assert out == F.Excluded(T=1.0, reason="too_few_snapshots", n_snapshots=1)
    assert isinstance(F.features_at(snaps, 2.0), F.Features)
    none = F.features_at(_snaps([2.5], [1]), 1.0)
    assert isinstance(none, F.Excluded) and none.n_snapshots == 0


def test_fixture_test_with_one_snapshot_by_1s_is_too_few(mini_tests, mini_snaps):
    table = data.features_table(mini_tests, mini_snaps, 1.0)
    assert "ndt-255xv_1791355924_00000000001F1652" not in table.ids
    assert table.n_too_few >= 2


def test_sequence_features_known_values() -> None:
    # 1.25 MB by 0.5 s (20 Mbps), 3.75 MB by 1.0 s: 2.5 MB in 0.5 s = 40 Mbps.
    snaps = _snaps(
        [0.5, 1.0],
        [1_250_000, 3_750_000],
        rtt_ms=[40.0, 60.0],
        min_rtt_ms=[20.0, 20.0],
        cwnd=[10.0, 20.0],
        bytes_retrans=[0.0, 375_000.0],
        rwnd_limited_s=[0.0, 0.25],
        sndbuf_limited_s=[0.1, 0.1],
        bbr_bw_mbps=[0.0, 50.0],
        delivery_rate_mbps=[18.0, 35.0],
        ca_state=np.array([0, 3]),
    )
    seq = F.sequence_features(snaps)
    col = {n: seq[:, i] for i, n in enumerate(F.SEQUENCE_FEATURE_NAMES)}
    np.testing.assert_allclose(col["t"], [0.5, 1.0])
    np.testing.assert_allclose(col["dt"], [0.0, 0.5])
    np.testing.assert_allclose(col["tput_cum"], np.log1p([20.0, 30.0]))
    np.testing.assert_allclose(col["tput_inst"], np.log1p([20.0, 40.0]))
    np.testing.assert_allclose(col["bbr_bw"], np.log1p([0.0, 50.0]))
    np.testing.assert_allclose(col["delivery_rate"], np.log1p([18.0, 35.0]))
    np.testing.assert_allclose(col["rtt_ratio"], [2.0, 3.0])
    np.testing.assert_allclose(col["cwnd"], np.log1p([10.0, 20.0]))
    np.testing.assert_allclose(col["retrans_rate"], [0.0, 0.1])
    np.testing.assert_allclose(col["rwnd_limited_frac"], [0.0, 0.25])
    np.testing.assert_allclose(col["sndbuf_limited_frac"], [0.2, 0.1])
    np.testing.assert_array_equal(col["ca_open"], [1, 0])
    np.testing.assert_array_equal(col["ca_recovery"], [0, 1])

    out = F.features_at(snaps, 1.0)
    assert isinstance(out, F.Features)
    agg = dict(zip(F.AGGREGATE_NUMERIC_NAMES, out.aggregate, strict=True))
    assert agg["last_tput_cum"] == pytest.approx(np.log1p(30.0))
    assert agg["tput_inst_max"] == pytest.approx(np.log1p(40.0))
    slope = (np.log1p(40.0) - np.log1p(20.0)) / 0.5
    assert agg["tput_inst_slope"] == pytest.approx(slope)
    assert agg["bbr_bw_slope"] == pytest.approx(np.log1p(50.0) / 0.5)
    assert agg["n_snapshots"] == 2
    assert agg["dt_mean"] == pytest.approx(0.5)
    assert agg["T"] == 1.0


def test_zero_denominators_stay_finite() -> None:
    snaps = _snaps([0.2, 0.2, 0.6], [0, 0, 1000], min_rtt_ms=[0.0, 0.0, 0.0])
    seq = F.sequence_features(snaps)
    assert np.isfinite(seq).all()


def test_limited_fractions_are_clipped_to_one() -> None:
    # 0.55 s of rwnd-limited time by 0.5 s: the kernel ran ahead of ElapsedTime.
    snaps = _snaps(
        [0.5, 1.0],
        [1_000, 2_000],
        rwnd_limited_s=[0.55, 0.6],
        sndbuf_limited_s=[0.7, 1.2],
    )
    seq = F.sequence_features(snaps)
    col = {n: seq[:, i] for i, n in enumerate(F.SEQUENCE_FEATURE_NAMES)}
    np.testing.assert_allclose(col["rwnd_limited_frac"], [1.0, 0.6])
    np.testing.assert_allclose(col["sndbuf_limited_frac"], [1.0, 1.0])


def test_rtt_ratio_is_one_at_the_minrtt_sentinel(mini_snaps) -> None:
    """The fixture's sentinel snapshot has min_rtt 0 (and RTT 0): ratio 1."""
    out = F.features_at(mini_snaps["ndt-ls4g6_1791351112_00000000003C7239"], 1.0)
    assert isinstance(out, F.Features)
    col = {n: out.sequence[:, i] for i, n in enumerate(F.SEQUENCE_FEATURE_NAMES)}
    assert col["min_rtt"][0] == 0.0
    assert col["rtt_ratio"][0] == 1.0
    assert col["min_rtt"][1] == pytest.approx(85.913)


def test_committed_data_has_no_sentinel_and_no_fraction_above_one() -> None:
    """On all 112k committed tests (every snapshot up to 3 s, so every T)."""
    snaps = data.load_snapshots()
    for f in ("min_rtt_ms", "bbr_min_rtt_ms"):
        v = snaps[f].to_numpy()
        assert v.max() < 10_000, f  # the sentinel was 4,294,967 ms
        assert np.count_nonzero(v == 0) == 31, f  # spec §3.4
    idx = [
        F.SEQUENCE_FEATURE_NAMES.index(c)
        for c in ("rwnd_limited_frac", "sndbuf_limited_frac")
    ]
    for s in data.snapshots_by_test(snaps).values():
        frac = F.sequence_features(s)[:, idx]
        assert frac.min() >= 0.0 and frac.max() <= 1.0


# --- Feature spec and encoding -----------------------------------------------------


def _rows(tests, snaps_by_id):
    """Kept rows at every T, and the test id of each."""
    tables = [data.features_table(tests, snaps_by_id, T) for T in F.T_VALUES]
    return [r for t in tables for r in t.rows], [i for t in tables for i in t.ids]


def test_fit_feature_spec_and_encode(mini_tests, mini_snaps) -> None:
    rows, ids = _rows(mini_tests, mini_snaps)
    spec = F.fit_feature_spec(rows, data.countries_of(mini_tests), ids)
    json.dumps(spec)  # plain, serializable
    assert spec["sequence_features"] == list(F.SEQUENCE_FEATURE_NAMES)
    assert spec["aggregate_features"][-1] == "country_other"
    assert None not in spec["countries"]
    n_agg = len(spec["aggregate_features"])
    assert len(spec["aggregate_mean"]) == len(spec["aggregate_std"]) == n_agg
    assert all(s > 0 for s in spec["sequence_std"] + spec["aggregate_std"])
    for name, m, s in zip(
        spec["aggregate_features"],
        spec["aggregate_mean"],
        spec["aggregate_std"],
        strict=True,
    ):
        if name.startswith(("country_", "last_ca_")):
            assert (m, s) == (0.0, 1.0)

    seq, agg = F.encode(rows[0], None, spec)
    assert seq.shape == (rows[0].sequence.shape[0], len(F.SEQUENCE_FEATURE_NAMES))
    assert agg.shape == (n_agg,)
    assert agg[-1] == 1.0  # missing country → other
    # Training aggregates standardize to mean ~0 (one-hot columns stay 0/1).
    stacked = np.stack([F.encode(r, None, spec)[1] for r in rows])
    cont = [
        i
        for i, n in enumerate(F.AGGREGATE_NUMERIC_NAMES)
        if not n.startswith("last_ca_")
    ]
    np.testing.assert_allclose(stacked[:, cont].mean(axis=0), 0.0, atol=1e-9)


def test_country_list_is_top_n_by_training_count() -> None:
    rows = [F.Features(1.0, np.zeros((2, 19)), np.zeros(26))]
    countries = ["US"] * 5 + ["DE"] * 3 + ["AT"] * 3 + [None] * 9
    countries += [f"X{i:02d}" for i in range(40)]
    spec = F.fit_feature_spec(rows, countries, ["a"])
    assert spec["countries"][:3] == ["US", "AT", "DE"]  # tie broken by code
    assert len(spec["countries"]) == F.N_COUNTRIES


def test_sequence_stats_use_each_tests_longest_cut() -> None:
    # Test "a" is kept at T = 1, 2, 3; test "b" (fast, already over by 3 s) only
    # at T = 1, 2. Sequence statistics must count each test's longest cut once.
    def seq(n: int, value: float) -> np.ndarray:
        x = np.zeros((n, len(F.SEQUENCE_FEATURE_NAMES)))
        x[:, 0] = value
        return x

    agg = np.zeros(len(F.AGGREGATE_NUMERIC_NAMES))
    rows = [
        F.Features(1.0, seq(2, 1.0), agg),
        F.Features(2.0, seq(4, 1.0), agg),
        F.Features(3.0, seq(6, 1.0), agg),
        F.Features(1.0, seq(2, 10.0), agg),
        F.Features(2.0, seq(3, 10.0), agg),
    ]
    ids = ["a", "a", "a", "b", "b"]
    spec = F.fit_feature_spec(rows, ["US", "US"], ids)
    # 6 rows of 1.0 from "a" at 3 s, 3 rows of 10.0 from "b" at 2 s.
    assert spec["sequence_mean"][0] == pytest.approx((6 * 1.0 + 3 * 10.0) / 9)
    assert spec["n_train_tests"] == 2
    assert spec["n_train_rows"] == 5
    # Row order doesn't matter.
    spec_rev = F.fit_feature_spec(rows[::-1], ["US", "US"], ids[::-1])
    assert spec_rev["sequence_mean"] == spec["sequence_mean"]
    with pytest.raises(ValueError, match="row_ids"):
        F.fit_feature_spec(rows, ["US"], ids[:-1])


# --- Parity: Parquet rows vs the ndt7 JSON the API receives ------------------------


def test_feature_parity_parquet_vs_ndt7_json(mini_snaps, mini_ndt7) -> None:
    assert set(mini_ndt7) == set(mini_snaps)
    kept = [
        (tid, r)
        for tid, s in mini_snaps.items()
        for T in F.T_VALUES
        if isinstance(r := F.features_at(s, T), F.Features)
    ]
    spec = F.fit_feature_spec(
        [r for _, r in kept], ["US"] * len(mini_snaps), [tid for tid, _ in kept]
    )
    for tid, measurements in mini_ndt7.items():
        from_json = data.snapshots_from_ndt7(measurements)
        from_parquet = mini_snaps[tid]
        for f in F.SNAPSHOT_FIELDS:
            np.testing.assert_array_equal(from_json[f], from_parquet[f], err_msg=f)
        for T in F.T_VALUES:
            a = F.features_at(from_parquet, T)
            b = F.features_at(from_json, T)
            if isinstance(a, F.Excluded):
                assert b == a
                continue
            assert isinstance(b, F.Features)
            np.testing.assert_array_equal(a.sequence, b.sequence)
            np.testing.assert_array_equal(a.aggregate, b.aggregate)
            for x, y in zip(
                F.encode(a, "US", spec), F.encode(b, "US", spec), strict=True
            ):
                np.testing.assert_array_equal(x, y)


# --- Import rule ---------------------------------------------------------------------


def test_features_imports_only_numpy_and_stdlib() -> None:
    tree = ast.parse(FEATURES_PY.read_text())
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    allowed = set(sys.stdlib_module_names) | {"numpy", "__future__"}
    assert roots <= allowed, f"non-NumPy imports in features.py: {roots - allowed}"
