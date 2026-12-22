"""train.py: ONNX parity, metric pinning, and the committed artifacts agreeing.

These tests retrain the served model on the committed data (about 30 s), reading
the training and validation splits only. The test split and the ASN hold-out are
scored by ``train.py`` and nowhere else.

**Pinning tolerances.** ``web/results.json`` names the platform it was made on
(``trained_on``; Linux aarch64). Retraining there gives the same numbers;
elsewhere XGBoost's floating-point sums can pick slightly different trees, so
retrained MdRE may differ by up to ``RETRAIN_TOL``. The committed ONNX file is
fixed, so scoring it again must agree to ``SCORE_TOL`` on any platform.

Ridge, the MLP and the GRU are not retrained here (minutes, and CI must not train
networks). Their committed validation scores are compared with the notebook's.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest

import train
from pathtrack import data, evaluation, features

ROOT = Path(__file__).resolve().parents[1]
RETRAIN_TOL = 0.005  # MdRE, i.e. 0.5 percentage points
SCORE_TOL = 1e-4  # MdRE, i.e. 0.01 percentage points
PARITY_ROWS = 1_000  # per T

# Validation MdRE at T = 1, 2, 3 s from notebook section 4.7, rounded to 0.1 points.
# NOTEBOOK_TOL covers that rounding (0.05 points) plus as much again.
NOTEBOOK_VALIDATION = {
    "ridge": [0.295, 0.208, 0.178],
    "mlp": [0.212, 0.133, 0.105],
    "gru": [0.211, 0.122, 0.097],
}
NOTEBOOK_TOL = 0.001  # MdRE, i.e. 0.1 percentage points
SETS = ["validation", "test", "asn_holdout", "asn_holdout_ex_largest"]
MODELS = ["served", "baseline_a", "baseline_b", "ridge", "mlp", "gru"]


@dataclass(frozen=True)
class Retrained:
    trained: train.Trained
    validation: train.Tables


@pytest.fixture(scope="module")
def results() -> dict[str, Any]:
    return json.loads((ROOT / "web" / "results.json").read_text())


@pytest.fixture(scope="module")
def committed_spec() -> dict[str, Any]:
    return json.loads((ROOT / "models" / "feature_spec.json").read_text())


@pytest.fixture(scope="module")
def committed_session() -> ort.InferenceSession:
    return _session((ROOT / "models" / "model.onnx").read_bytes())


@pytest.fixture(scope="module")
def retrained() -> Retrained:
    sets = evaluation.split(data.load_tests())
    snaps_by_id = data.snapshots_by_test(data.load_snapshots())
    train_tables = train.tables_by_t(sets["train"], snaps_by_id)
    validation = train.tables_by_t(sets["validation"], snaps_by_id)
    return Retrained(train.fit(sets["train"], train_tables, validation), validation)


def _session(model: bytes) -> ort.InferenceSession:
    return ort.InferenceSession(model, providers=["CPUExecutionProvider"])


def _mdre(rows: list[dict[str, Any]]) -> list[float]:
    return [row["mdre"] for row in rows]


def test_onnx_matches_xgboost(retrained: Retrained) -> None:
    """ONNX Runtime vs the original model on a fixed batch from every T."""
    trained = retrained.trained
    X = np.concatenate(
        [
            train.design(t, trained.spec)[:PARITY_ROWS]
            for t in retrained.validation.values()
        ]
    )
    assert X.shape == (PARITY_ROWS * len(features.T_VALUES), 57)
    session = _session(train.export_onnx(trained))
    assert train.parity_gap(trained, session, X) <= train.PARITY_TOLERANCE
    # One row at a time, as the API calls it.
    one = train.predict_onnx(session, X[:1])
    assert one == pytest.approx(trained.model.predict(X[:1]), abs=1e-4)


def test_retraining_reproduces_results(
    retrained: Retrained, results: dict[str, Any], committed_spec: dict[str, Any]
) -> None:
    trained = retrained.trained
    session = _session(train.export_onnx(trained))
    report = train.score(
        retrained.validation, {"served": train.served_predictor(session, trained.spec)}
    )
    pinned = results["sets"]["validation"]
    assert _mdre(report["served"]) == pytest.approx(
        _mdre(pinned["served"]), abs=RETRAIN_TOL
    )
    # The feature spec has no training randomness: only rounding may differ.
    assert trained.spec.keys() == committed_spec.keys()
    for key, value in committed_spec.items():
        if key.endswith(("_mean", "_std")):
            assert trained.spec[key] == pytest.approx(value, rel=1e-6, abs=1e-9)
        else:
            assert trained.spec[key] == value


def test_committed_model_gives_the_committed_results(
    retrained: Retrained,
    results: dict[str, Any],
    committed_session: ort.InferenceSession,
    committed_spec: dict[str, Any],
) -> None:
    """model.onnx + feature_spec.json + results.json come from the same run."""
    served = train.served_predictor(committed_session, committed_spec)
    report = train.score(retrained.validation, {"served": served, **train.BASELINES})
    pinned = results["sets"]["validation"]
    for name, rows in report.items():
        for row, expected in zip(rows, pinned[name], strict=True):
            assert row == pytest.approx(expected, abs=SCORE_TOL), name


def test_committed_model_shape(
    committed_session: ort.InferenceSession, committed_spec: dict[str, Any]
) -> None:
    (x,), (y,) = committed_session.get_inputs(), committed_session.get_outputs()
    assert (x.name, x.type) == ("x", "tensor(float)")
    assert x.shape[1] == len(committed_spec["aggregate_features"])
    assert y.name == "log_mbps"


def test_results_schema(results: dict[str, Any]) -> None:
    assert {"platform", "python", "xgboost"} == results["trained_on"].keys()
    assert results["model"]["params"] == train.XGB_PARAMS
    assert list(results["sets"]) == SETS
    for by_model in results["sets"].values():
        assert list(by_model) == MODELS
        for rows in by_model.values():
            assert [row["T"] for row in rows] == list(features.T_VALUES)
            assert all({"mdre", "p90_re", "within_15"} <= row.keys() for row in rows)
    for row in results["sets"]["validation"]["served"]:
        entry = results["expected_error"][f"{row['T']:g}"]
        assert entry["median_rel"] == row["mdre"]
        assert entry["source"] == f"validation, T={row['T']:g}s"


def test_model_version_names_the_committed_file(results: dict[str, Any]) -> None:
    onnx_bytes = (ROOT / "models" / "model.onnx").read_bytes()
    trained_on = datetime.strptime(results["model_version"][:10], "%Y.%m.%d")
    assert results["model_version"] == train.model_version(trained_on, onnx_bytes)
    assert re.fullmatch(
        r"\d{4}\.\d{2}\.\d{2}-xgb-[0-9a-f]{6}", results["model_version"]
    )


def test_other_models_match_the_notebook(results: dict[str, Any]) -> None:
    for name, expected in NOTEBOOK_VALIDATION.items():
        got = _mdre(results["sets"]["validation"][name])
        assert got == pytest.approx(expected, abs=NOTEBOOK_TOL), name


def test_other_models_settings(results: dict[str, Any]) -> None:
    """The committed scores come from the settings train.py has now."""
    info = results["other_models"]
    assert info["ridge"]["params"] == {"alpha": train.RIDGE_ALPHA}
    for name, cfg in train.NN_CONFIGS.items():
        assert info[name]["params"] == asdict(cfg) | {"seed": 42}


def test_breakdowns_add_up(results: dict[str, Any]) -> None:
    """Throughput buckets cover every test-split test; ten countries are listed."""
    test_set = results["sets"]["test"]
    for name in ("served", "baseline_a"):
        by_speed = results["test_breakdowns"]["by_throughput_mbps"][name]
        by_country = results["test_breakdowns"]["by_country"][name]
        for total in test_set[name]:
            rows = [r for r in by_speed if r["T"] == total["T"]]
            assert [r["group"] for r in rows] == list(evaluation.THROUGHPUT_BUCKETS)
            assert sum(r["n"] for r in rows) == total["n"]
            assert len([r for r in by_country if r["T"] == total["T"]]) == 10


def test_bytes_sent(results: dict[str, Any]) -> None:
    assert list(results["bytes_sent"]) == SETS
    for name, rows in results["bytes_sent"].items():
        assert [r["n"] for r in rows] == [
            r["n"] for r in results["sets"][name]["served"]
        ]
        for key in ("median_share", "share_of_total"):
            shares = [r[key] for r in rows]
            assert 0 < shares[0] < shares[1] < shares[2] < 1


def _only_default_models(results: dict[str, Any]) -> train.Reports:
    return {
        name: {m: copy.deepcopy(by_model[m]) for m in MODELS[:3]}
        for name, by_model in results["sets"].items()
    }


def test_default_run_keeps_the_other_models(
    results: dict[str, Any], committed_spec: dict[str, Any]
) -> None:
    reports = _only_default_models(results)
    previous = train.Previous(results, committed_spec)
    info = train.keep_other_models(previous, reports, committed_spec)
    assert info == results["other_models"]
    assert reports == results["sets"]


@pytest.mark.parametrize("change", ["baseline_a", "baseline_b", "mean", "countries"])
def test_default_run_rejects_stale_scores(
    results: dict[str, Any], committed_spec: dict[str, Any], change: str
) -> None:
    reports, spec = _only_default_models(results), copy.deepcopy(committed_spec)
    if change == "mean":
        spec["aggregate_mean"][0] *= 1.001
    elif change == "countries":
        spec["countries"].reverse()
    else:
        reports["test"][change][0]["mdre"] += 0.001
    before = copy.deepcopy(reports)
    with pytest.raises(RuntimeError, match="--all-models"):
        train.keep_other_models(train.Previous(results, committed_spec), reports, spec)
    assert reports == before


def test_default_run_without_previous_results(
    results: dict[str, Any], committed_spec: dict[str, Any]
) -> None:
    reports = _only_default_models(results)
    assert train.keep_other_models(None, reports, committed_spec) == {}
    assert reports == _only_default_models(results)
