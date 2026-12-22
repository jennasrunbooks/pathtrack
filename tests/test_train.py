"""train.py: ONNX parity, metric pinning, and the committed artifacts agreeing.

These tests retrain the served model on the committed data (about 30 s), reading
the training and validation splits only. The test split and the ASN hold-out are
scored by ``train.py`` and nowhere else.

**Pinning tolerances.** ``web/results.json`` names the platform it was made on
(``trained_on``; Linux aarch64). Retraining there gives the same numbers;
elsewhere XGBoost's floating-point sums can pick slightly different trees, so
retrained MdRE may differ by up to ``RETRAIN_TOL``. The committed ONNX file is
fixed, so scoring it again must agree to ``SCORE_TOL`` on any platform.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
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
    report = train.score(retrained.validation, session, trained.spec)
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
    report = train.score(retrained.validation, committed_session, committed_spec)
    pinned = results["sets"]["validation"]
    assert report.keys() == pinned.keys()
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
    # A committed model must come from committed code: no "-dirty", no "nogit".
    assert re.fullmatch(
        r"\d{4}\.\d{2}\.\d{2}-xgb-[0-9a-f]{6}", results["model_version"]
    )
    assert {"platform", "python", "xgboost"} == results["trained_on"].keys()
    assert results["model"]["params"] == train.XGB_PARAMS
    assert list(results["sets"]) == [
        "validation",
        "test",
        "asn_holdout",
        "asn_holdout_ex_largest",
    ]
    for by_model in results["sets"].values():
        assert list(by_model) == ["served", "baseline_a", "baseline_b"]
        for rows in by_model.values():
            assert [row["T"] for row in rows] == list(features.T_VALUES)
            assert all({"mdre", "p90_re", "within_15"} <= row.keys() for row in rows)
    for row in results["sets"]["validation"]["served"]:
        entry = results["expected_error"][f"{row['T']:g}"]
        assert entry["median_rel"] == row["mdre"]
        assert entry["source"] == f"validation, T={row['T']:g}s"


@pytest.mark.parametrize(
    ("sha", "status", "expected"),
    [
        ("a41c09ffffff", "", "2026.12.24-xgb-a41c09"),
        ("a41c09ffffff", " M train.py", "2026.12.24-xgb-a41c09-dirty"),
        (None, None, "2026.12.24-xgb-nogit"),
    ],
)
def test_model_version(
    monkeypatch: pytest.MonkeyPatch,
    sha: str | None,
    status: str | None,
    expected: str,
) -> None:
    monkeypatch.setattr(
        train, "_git", lambda *args: sha if args[0] == "rev-parse" else status
    )
    assert train.model_version(datetime(2026, 12, 24, tzinfo=UTC)) == expected
