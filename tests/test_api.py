"""predict.py: endpoints, the T rule, strict ndt7 validation, examples, metrics.

Most tests run against the stub regressor in ``tests/fixtures/`` and the committed
early-stop classifier; the bundled examples run against both committed models. No network: FastAPI's ``TestClient`` calls the app in-process.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import predict
from pathtrack import data, features

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
SPEC_EXAMPLE = json.loads((FIXTURES / "ndt7-spec-example.json").read_text())
RESULTS = json.loads((ROOT / "web" / "results.json").read_text())
STUB = FIXTURES / "stub_model.onnx"
SYNTHETIC = json.loads((FIXTURES / "synthetic.json").read_text())


@pytest.fixture
def make_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Any]:
    """A factory for clients on the stub model; ``results`` writes results.json."""
    clients: list[TestClient] = []

    def make(results: object | None = None) -> TestClient:
        results_path = tmp_path / "results.json"
        if results is not None:
            results_path.write_text(json.dumps(results))
        monkeypatch.setenv("PATHTRACK_MODEL", str(STUB))
        monkeypatch.setenv("PATHTRACK_RESULTS", str(results_path))
        monkeypatch.delenv("PATHTRACK_EXAMPLES", raising=False)
        client = TestClient(predict.app)
        client.__enter__()  # runs the lifespan: loads model, results, examples
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client: Any) -> TestClient:
    return make_client()


def body_with(**tcp_changes: object) -> dict[str, Any]:
    """The synthetic example with fields changed in its first server TCPInfo."""
    body = copy.deepcopy(SYNTHETIC)
    first = next(m for m in body["measurements"] if "TCPInfo" in m)
    first["TCPInfo"].update(tcp_changes)
    return body


# --- Endpoints ------------------------------------------------------------------


def test_healthz(client: TestClient) -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": None}


def test_both_models_run_on_one_thread(client: TestClient) -> None:
    """ONNX Runtime's default pool spins while idle and wastes the pods' CPU."""
    service = predict.app.state.service
    for session in (service.session, service.stop_session):
        assert session.get_session_options().intra_op_num_threads == 1


def test_index_is_the_results_page(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert 'getJson("results.json")' in r.text
    assert "The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22" in r.text
    assert 'href="docs"' in r.text
    assert 'href="https://github.com/jennasrunbooks/pathtrack"' in r.text
    for name in ("fast", "slow", "lossy"):
        assert f'data-example="{name}"' in r.text
        assert client.post(f"/predict/example/{name}").status_code == 200


def test_index_loads_nothing_external_and_hardcodes_no_result() -> None:
    page = predict.INDEX_PATH.read_text()
    assert not re.search(r"<script[^>]+src=|@import|url\(", page)
    assert re.findall(r'<link[^>]+href="([^"]*)"', page) == ["data:,"]
    # Results are shown as percentages, so none may appear in the page itself.
    # 100% is CSS, and 15% is the early-stop tolerance; neither is a result.
    assert set(re.findall(r"\d[\d.]*%", page)) <= {"100%", "15%"}
    assert str(RESULTS["asn_holdout"]["largest_asn"]) not in page
    assert RESULTS["model"]["name"] not in page


def test_results_json_is_the_file_the_api_uses(make_client: Any) -> None:
    r = make_client(RESULTS).get("/results.json")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    assert r.json() == RESULTS


def test_results_json_404_without_the_file(client: TestClient) -> None:
    assert client.get("/results.json").status_code == 404


def test_results_json_has_what_the_page_shows() -> None:
    """Every key ``web/index.html`` reads, for each set, model and T."""
    assert RESULTS["model"]["name"] and RESULTS["model_version"]
    assert {"n_asns", "largest_asn", "largest_asn_share"} <= set(RESULTS["asn_holdout"])
    for name in ("test", "asn_holdout", "asn_holdout_ex_largest"):
        for model in ("served", "baseline_a", "baseline_b"):
            rows = RESULTS["sets"][name][model]
            assert [row["T"] for row in rows] == [1.0, 2.0, 3.0]
            assert all({"mdre", "share_excluded", "n_total"} <= set(r) for r in rows)
        sent = RESULTS["bytes_sent"][name]
        assert [row["T"] for row in sent] == [1.0, 2.0, 3.0]
        assert all("median_share" in row for row in sent)

    policies = RESULTS["early_stop"]["sets"]["test"]
    assert policies["head_0.49"]["threshold"] == predict.STOP_THRESHOLD
    for name, T in (("fixed_1s", 1.0), ("fixed_2s", 2.0), ("fixed_3s", 3.0)):
        assert policies[name]["T"] == T
    for name in ("head_0.49", "fixed_1s", "fixed_2s", "fixed_3s"):
        assert {"n", "stopped", "bytes_saved_at_t", "over_15"} <= set(policies[name])


def test_served_model_is_worse_than_baseline_a_on_slow_tests() -> None:
    """The page says so in words; if a retrain changes it, change the text."""
    by_speed = RESULTS["test_breakdowns"]["by_throughput_mbps"]
    served, baseline = (
        {row["T"]: row["mdre"] for row in by_speed[model] if row["group"] == "<10"}
        for model in ("served", "baseline_a")
    )
    assert list(served) == list(baseline) == [1.0, 2.0, 3.0]
    assert all(served[T] > baseline[T] for T in served)


def test_predict_happy_path(client: TestClient) -> None:
    r = client.post("/predict", json=SYNTHETIC)
    assert r.status_code == 200
    body = r.json()
    # 42 Mbps for 10 s is 52.5 MB; the latest BytesAcked is 10,680,537. The stub's
    # float32 log(42) moves the estimate by a few bytes.
    assert body.pop("bytes_saved_est") == pytest.approx(52.5e6 - 10_680_537, abs=100)
    assert body.pop("confidence") == pytest.approx(0.6224, abs=1e-3)
    assert body == {
        "predicted_mbps": 42.0,  # the stub's constant
        "T_s": 2.0,
        "elapsed_s": 2.009,  # latest TCPInfo.ElapsedTime, 2,009,000 µs
        "decision": "stop",
        "expected_error": None,  # no results.json
        "model_version": None,
    }


def test_predict_accepts_unsorted_messages_and_skips_non_server_ones(
    client: TestClient,
) -> None:
    body = copy.deepcopy(SYNTHETIC)
    body["measurements"].reverse()
    body["measurements"].append({"AppInfo": {"NumBytes": 1, "ElapsedTime": 9}})
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert r.json()["elapsed_s"] == 2.009


def test_expected_error_and_version_come_from_results_json(make_client: Any) -> None:
    results = {
        "model_version": "2026.12.24-stub-000000",
        "expected_error": {
            "1": {"median_rel": 0.21, "source": "validation, T=1s"},
            "2": {"median_rel": 0.12, "source": "validation, T=2s"},
        },
    }
    client = make_client(results)
    body = client.post("/predict", json=SYNTHETIC).json()
    assert body["model_version"] == results["model_version"]
    assert body["expected_error"] == results["expected_error"]["2"]  # T_s is 2
    assert client.get("/healthz").json()["model_version"] == results["model_version"]


def test_malformed_results_json_gives_nulls(make_client: Any) -> None:
    client = make_client(
        {"model_version": 3, "expected_error": {"2": {"median_rel": "x"}}}
    )
    body = client.post("/predict", json=SYNTHETIC).json()
    assert body["model_version"] is None and body["expected_error"] is None


@pytest.mark.parametrize("name", ["nope", "FAST", "fast.json", "..%2Fdata"])
def test_unknown_example_404(client: TestClient, name: str) -> None:
    r = client.post(f"/predict/example/{name}")
    assert r.status_code == 404


def test_missing_model_fails_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATHTRACK_MODEL", "/nonexistent/model.onnx")
    with pytest.raises(FileNotFoundError, match="PATHTRACK_MODEL"):
        with TestClient(predict.app):
            pass


def test_missing_stop_model_fails_startup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(predict, "STOP_MODEL_PATH", tmp_path / "stop.onnx")
    monkeypatch.setenv("PATHTRACK_MODEL", str(STUB))
    with pytest.raises(FileNotFoundError, match=r"stop\.onnx"):
        with TestClient(predict.app):
            pass


def test_feature_spec_checks_every_model(tmp_path: Path) -> None:
    """The stop model alone is enough to fail the width check."""
    stop = predict.load_model(predict.STOP_MODEL_PATH)
    spec = predict.load_feature_spec(predict.FEATURE_SPEC_PATH, stop)
    spec["aggregate_features"].pop()
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="'pathtrack_stop' takes input"):
        predict.load_feature_spec(tmp_path / "spec.json", stop)


def test_model_with_another_input_width_fails_startup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = json.loads(predict.FEATURE_SPEC_PATH.read_text())
    spec["aggregate_features"].pop()
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    monkeypatch.setattr(predict, "FEATURE_SPEC_PATH", tmp_path / "spec.json")
    monkeypatch.setenv("PATHTRACK_MODEL", str(STUB))
    with pytest.raises(ValueError, match="aggregate features"):
        with TestClient(predict.app):
            pass


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"measurements": []}, id="malformed"),
        pytest.param(
            {"measurements": SYNTHETIC["measurements"][:3]}, id="ends-before-1s"
        ),
    ],
)
def test_invalid_example_fails_startup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: object
) -> None:
    (tmp_path / "broken.json").write_text(json.dumps(body))
    monkeypatch.setenv("PATHTRACK_MODEL", str(STUB))
    monkeypatch.setenv("PATHTRACK_EXAMPLES", str(tmp_path))
    with pytest.raises(ValueError, match="invalid example"):
        with TestClient(predict.app):
            pass


# --- Which T a request uses (spec §6) ---------------------------------------------


def body_at(*times_s: float) -> dict[str, Any]:
    """A body with one server measurement at each time (s), bytes growing with it."""
    template = next(m for m in SYNTHETIC["measurements"] if "TCPInfo" in m)
    measurements = []
    for t in times_s:
        m = copy.deepcopy(template)
        m["TCPInfo"]["ElapsedTime"] = round(t * 1e6)
        m["TCPInfo"]["BytesAcked"] = round(t * 6e6)
        measurements.append(m)
    return {"measurements": measurements}


@pytest.mark.parametrize(
    ("latest_s", "T"),
    [(1.0, 1.0), (1.4, 1.0), (2.0, 2.0), (2.5, 2.0), (3.0, 3.0), (7.0, 3.0)],
)
def test_t_is_the_largest_cut_at_or_before_the_latest_measurement(
    make_client: Any, latest_s: float, T: float
) -> None:
    client = make_client(RESULTS)
    r = client.post("/predict", json=body_at(0.3, 0.6, latest_s))
    assert r.status_code == 200, r.text
    assert r.json()["T_s"] == T
    assert r.json()["elapsed_s"] == latest_s
    assert r.json()["expected_error"] == RESULTS["expected_error"][f"{T:g}"]


def test_latest_measurement_under_1s_422(client: TestClient) -> None:
    r = client.post("/predict", json=body_at(0.3, 0.6, 0.9))
    assert r.status_code == 422
    (error,) = r.json()["detail"]
    assert error["loc"] == ["body", "measurements"]
    assert "0.9 s" in error["msg"] and "1 s or later" in error["msg"]


@pytest.mark.parametrize("times", [(1.0,), (0.5, 1.4), (2.0,), (1.2, 1.8)])
def test_fewer_than_2_snapshots_by_t_422(
    client: TestClient, times: tuple[float, ...]
) -> None:
    r = client.post("/predict", json=body_at(*times))
    assert r.status_code == 422
    (error,) = r.json()["detail"]
    assert "at least 2" in error["msg"]


def _input(body: dict[str, Any]) -> np.ndarray:
    """The model input predict.py builds for a body."""
    request = predict.PredictRequest.model_validate(body)
    spec = json.loads(predict.FEATURE_SPEC_PATH.read_text())
    row, *_ = predict.request_features(request)
    return predict.model_input(row, request.country, spec)


def test_measurements_after_t_change_nothing() -> None:
    by_t = body_at(0.3, 0.8)
    a, b = copy.deepcopy(by_t), copy.deepcopy(by_t)
    a["measurements"] += body_at(1.1)["measurements"]
    late = body_at(1.9)["measurements"]
    late[0]["TCPInfo"].update(BytesAcked=10**9, CAState=4, RTT=900_000)
    b["measurements"] += late
    np.testing.assert_array_equal(_input(a), _input(b))


# --- Early-stop decision (spec §5.2, §6) --------------------------------------------


def test_stop_threshold_is_the_one_train_py_scored() -> None:
    train = pytest.importorskip("train")
    assert predict.STOP_THRESHOLD == train.STOP_THRESHOLDS[0]


@pytest.mark.parametrize(
    ("confidence", "mbps", "bytes_acked", "expected"),
    [
        pytest.param(0.4899, 80.0, 10**7, ("continue", None), id="just-below"),
        pytest.param(0.49, 80.0, 10**7, ("stop", 90_000_000), id="at-threshold"),
        pytest.param(0.4901, 80.0, 10**7, ("stop", 90_000_000), id="just-above"),
        pytest.param(0.9, 800.0, 10**8, ("stop", 150_000_000), id="250-MB-cap"),
        pytest.param(0.9, 800.0, 3 * 10**8, ("stop", 0), id="never-negative"),
    ],
)
def test_stop_advice(
    confidence: float, mbps: float, bytes_acked: int, expected: tuple[str, int | None]
) -> None:
    assert predict.stop_advice(confidence, mbps, bytes_acked) == expected


def test_bytes_saved_counts_from_the_latest_measurement(client: TestClient) -> None:
    """The decision uses the first T s; the bytes already sent are as of now."""
    now, later = copy.deepcopy(SYNTHETIC), copy.deepcopy(SYNTHETIC)
    latest = max(
        (m for m in later["measurements"] if "TCPInfo" in m),
        key=lambda m: m["TCPInfo"]["ElapsedTime"],
    )
    extra = copy.deepcopy(latest)
    extra["TCPInfo"]["ElapsedTime"] = 2_900_000
    extra["TCPInfo"]["BytesAcked"] += 5_000_000
    later["measurements"].append(extra)
    a = client.post("/predict", json=now).json()
    b = client.post("/predict", json=later).json()
    assert a["T_s"] == b["T_s"] == 2.0
    assert a["confidence"] == b["confidence"]
    assert a["bytes_saved_est"] - b["bytes_saved_est"] == 5_000_000


# --- Country ----------------------------------------------------------------------


def test_country_reaches_the_one_hot() -> None:
    names = json.loads(predict.FEATURE_SPEC_PATH.read_text())["aggregate_features"]

    def on(country: str | None) -> list[str]:
        x = _input(SYNTHETIC | {"country": country})[0]
        return [n for n, v in zip(names, x, strict=True) if "country_" in n and v == 1]

    assert on("US") == ["country_US"]
    assert on(None) == on("AQ") == ["country_other"]


@pytest.mark.parametrize("country", ["us", "USA", "", 1])
def test_malformed_country_422(client: TestClient, country: object) -> None:
    r = client.post("/predict", json=SYNTHETIC | {"country": country})
    assert r.status_code == 422


# --- Bundled examples, on the committed model ---------------------------------------


@pytest.fixture(scope="module")
def real_client() -> Iterator[TestClient]:
    """The app as ``make serve`` starts it: no PATHTRACK_* settings."""
    with pytest.MonkeyPatch.context() as mp:
        for name in ("MODEL", "RESULTS", "EXAMPLES"):
            mp.delenv(f"PATHTRACK_{name}", raising=False)
        with TestClient(predict.app) as c:
            yield c


@pytest.mark.parametrize(
    ("name", "confidence", "decision"),
    [("fast", 0.90, "stop"), ("slow", 0.29, "continue"), ("lossy", 0.41, "continue")],
)
def test_example_matches_the_training_pipeline(
    real_client: TestClient, name: str, confidence: float, decision: str
) -> None:
    """Example JSON → API equals committed Parquet → ``train.design`` → ONNX."""
    train = pytest.importorskip("train")
    body = json.loads((ROOT / "examples" / f"{name}.json").read_text())
    only = [("id", "==", body["test_id"])]
    raw = pd.read_parquet(data.DATA_DIR / data.SNAPSHOTS_FILE, filters=only)
    test = pd.read_parquet(data.DATA_DIR / data.TESTS_FILE, filters=only).iloc[0]
    row = features.features_at(
        data.convert_raw({c: raw[c].to_numpy() for c in data.RAW_TO_CANONICAL}), 2.0
    )
    assert isinstance(row, features.Features)
    table = data.FeatureTable(
        T=2.0,
        ids=[body["test_id"]],
        rows=[row],
        countries=[test["country"]],
        y_mbps=[float(test["mean_throughput_mbps"])],
        n_total=1,
        n_test_over=0,
        n_too_few=0,
    )
    X = train.design(table, json.loads(predict.FEATURE_SPEC_PATH.read_text()))
    np.testing.assert_array_equal(_input(body), X)

    session = ort.InferenceSession(str(predict.MODEL_PATH))
    expected = float(np.exp(train.predict_onnx(session, X)[0]))
    r = real_client.post(f"/predict/example/{name}")
    assert r.status_code == 200
    assert r.json() == real_client.post("/predict", json=body).json()
    assert r.json()["predicted_mbps"] == pytest.approx(expected, abs=0.006)
    assert r.json()["T_s"] == 2.0
    assert r.json()["expected_error"] == RESULTS["expected_error"]["2"]
    assert r.json()["model_version"] == RESULTS["model_version"]

    # Loaded as the API does: the thread count can change the last float32 digit.
    stop = predict.load_model(predict.STOP_MODEL_PATH)
    assert r.json()["confidence"] == float(train.predict_stop_onnx(stop, X)[0])
    assert r.json()["confidence"] == pytest.approx(confidence, abs=0.005)
    assert r.json()["decision"] == decision
    assert (r.json()["bytes_saved_est"] is None) == (decision == "continue")

    # examples/README.md states each test's id and real final throughput.
    lines = (ROOT / "examples" / "README.md").read_text().splitlines()
    (line,) = [x for x in lines if x.startswith(f"| `{name}` |")]
    assert body["test_id"] in line
    assert f"{test['mean_throughput_mbps']:.1f} Mbps" in line


# --- M-Lab's documented message shape (ndt7 spec, "Measurement message") ------------

# TCP_INFO fields the model needs that the spec's example doesn't show.
BEYOND_SPEC = {"SndCwnd": 10, "TotalRetrans": 0, "CAState": 0, "DeliveryRate": 1234}
# In the spec's example, but not model inputs, so the API ignores them.
UNUSED = {"BytesReceived", "BytesSent"}


def test_spec_example_field_names_match_the_request_model() -> None:
    fields = set(predict.TCPInfoBlock.model_fields)
    spec_fields = set(SPEC_EXAMPLE["TCPInfo"])
    assert spec_fields - fields == UNUSED
    assert fields - spec_fields == set(BEYOND_SPEC)


def test_spec_example_as_published_422_names_the_missing_fields(
    client: TestClient,
) -> None:
    r = client.post("/predict", json={"measurements": [SPEC_EXAMPLE]})
    assert r.status_code == 422
    errors = r.json()["detail"]
    # Only missing fields: every published value passes the integer rules.
    assert {e["type"] for e in errors} == {"missing"}
    assert {e["loc"][-1] for e in errors} == set(BEYOND_SPEC)


def test_spec_example_with_the_missing_fields_is_accepted(client: TestClient) -> None:
    first = copy.deepcopy(SPEC_EXAMPLE)
    first["TCPInfo"] |= BEYOND_SPEC
    assert "BBRInfo" not in first
    predict.PredictRequest.model_validate({"measurements": [first]})

    # The example is one message at 1.2 ms; add the same one at 1 s to predict.
    second = copy.deepcopy(first)
    second["TCPInfo"]["ElapsedTime"] = 1_000_000
    r = client.post("/predict", json={"measurements": [first, second]})
    assert r.status_code == 200, r.text
    assert r.json()["T_s"] == 1.0


# --- Validation: strict, non-negative integers (QA note on #21) -----------------

UINT32_MAX = 2**32 - 1


@pytest.mark.parametrize(
    "body",
    [
        pytest.param([], id="not-an-object"),
        pytest.param({}, id="no-measurements"),
        pytest.param({"measurements": []}, id="empty-list"),
        pytest.param(
            {"measurements": [{"AppInfo": {"NumBytes": 1, "ElapsedTime": 1}}]},
            id="no-server-measurement",
        ),
        pytest.param(body_with(BytesAcked=1.5), id="float"),
        pytest.param(body_with(BytesAcked=1.0), id="integral-float"),
        pytest.param(body_with(BytesAcked="5523480"), id="string"),
        pytest.param(body_with(SndCwnd=True), id="bool"),
        pytest.param(body_with(SndCwnd=None), id="null"),
        pytest.param(body_with(ElapsedTime=-1), id="negative-time"),
        pytest.param(body_with(TotalRetrans=-3), id="negative-counter"),
        pytest.param(body_with(CAState=5), id="ca-state-5"),
        pytest.param(body_with(CAState=-1), id="ca-state-negative"),
        pytest.param(body_with(RTT=UINT32_MAX + 1), id="rtt-over-uint32"),
        pytest.param(body_with(BytesAcked=2**63), id="over-int64"),
    ],
)
def test_malformed_body_422(client: TestClient, body: object) -> None:
    r = client.post("/predict", json=body)
    assert r.status_code == 422, r.text


def test_missing_tcpinfo_field_422(client: TestClient) -> None:
    body = copy.deepcopy(SYNTHETIC)
    first = next(m for m in body["measurements"] if "TCPInfo" in m)
    del first["TCPInfo"]["DeliveryRate"]
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert "DeliveryRate" in r.text


def test_bbr_values_validated_too(client: TestClient) -> None:
    body = copy.deepcopy(SYNTHETIC)
    first = next(m for m in body["measurements"] if "TCPInfo" in m)
    first["BBRInfo"]["BW"] = -1
    assert client.post("/predict", json=body).status_code == 422


def test_boundary_values_accepted(client: TestClient) -> None:
    # The "no RTT sample yet" sentinel (spec §3.4) and every valid CAState.
    for ca_state in range(5):
        body = body_with(MinRTT=UINT32_MAX, CAState=ca_state)
        assert client.post("/predict", json=body).status_code == 200


def test_missing_bbrinfo_is_allowed(client: TestClient) -> None:
    body = copy.deepcopy(SYNTHETIC)
    for m in body["measurements"]:
        m.pop("BBRInfo", None)
    assert client.post("/predict", json=body).status_code == 200


# --- Metrics --------------------------------------------------------------------


def _sample(text: str, prefix: str) -> float:
    """The value of the first exposition line starting with ``prefix`` (0 if none)."""
    for line in text.splitlines():
        if line.startswith(prefix):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def test_metrics_expose_counters_and_histograms(client: TestClient) -> None:
    ok = 'pathtrack_predict_requests_total{route="/predict",status="200"}'
    bad = 'pathtrack_predict_requests_total{route="/predict",status="422"}'
    ex = (
        'pathtrack_predict_requests_total{route="/predict/example/{name}",status="200"}'
    )
    stop = 'pathtrack_decisions_total{decision="stop"}'
    go_on = 'pathtrack_decisions_total{decision="continue"}'
    before = client.get("/metrics").text

    client.post("/predict", json=SYNTHETIC)
    client.post("/predict", json={})
    client.post("/predict/example/slow")
    r = client.get("/metrics")

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    after = r.text
    assert _sample(after, ok) == _sample(before, ok) + 1
    assert _sample(after, bad) == _sample(before, bad) + 1
    assert _sample(after, ex) == _sample(before, ex) + 1
    assert _sample(after, stop) == _sample(before, stop) + 1  # synthetic
    assert _sample(after, go_on) == _sample(before, go_on) + 1  # slow
    for name in ("pathtrack_inference_seconds", "pathtrack_predicted_mbps"):
        count = f"{name}_count"
        assert _sample(after, count) == _sample(before, count) + 2
    assert 'pathtrack_predicted_mbps_bucket{le="50.0"}' in after


# --- /docs ----------------------------------------------------------------------


def test_openapi_lists_endpoints_with_units(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) == {
        "/",
        "/results.json",
        "/predict",
        "/predict/example/{name}",
        "/healthz",
        "/metrics",
    }
    tcp = schema["components"]["schemas"]["TCPInfoBlock"]["properties"]
    assert set(tcp) == {
        "ElapsedTime",
        "BytesAcked",
        "RTT",
        "RTTVar",
        "MinRTT",
        "SndCwnd",
        "TotalRetrans",
        "BytesRetrans",
        "CAState",
        "RWndLimited",
        "SndBufLimited",
        "BusyTime",
        "DeliveryRate",
    }
    assert "µs" in tcp["ElapsedTime"]["description"]
    assert "bytes/s" in tcp["DeliveryRate"]["description"]
    bbr = schema["components"]["schemas"]["BBRInfoBlock"]["properties"]
    assert "bytes/s" in bbr["BW"]["description"]
    assert client.get("/docs").status_code == 200


# --- Imports and the stub model -------------------------------------------------

TRAINING_ONLY = ("torch", "xgboost", "sklearn", "pandas", "mlflow", "onnx")


def test_predict_imports_no_training_packages() -> None:
    code = (
        "import sys, predict; "
        f"bad = [m for m in {TRAINING_ONLY!r} if m in sys.modules]; "
        "print(','.join(bad))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "", f"predict.py imported {out.stdout.strip()}"


def test_stub_model_matches_its_build_script() -> None:
    pytest.importorskip("onnx")
    spec = importlib.util.spec_from_file_location(
        "make_stub_model", FIXTURES / "make_stub_model.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.build().SerializeToString() == STUB.read_bytes()
