"""predict.py: endpoints, strict ndt7 validation, metrics, imports, the stub model.

Runs against the stub ONNX model in ``tests/fixtures/`` (plan line 9 ships the
real one). No network: FastAPI's ``TestClient`` calls the app in-process.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import predict

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
STUB = FIXTURES / "stub_model.onnx"
SYNTHETIC = json.loads((ROOT / "examples" / "synthetic.json").read_text())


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


def test_index_is_a_placeholder_page(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/docs" in r.text and "M-Lab" in r.text


def test_predict_happy_path(client: TestClient) -> None:
    r = client.post("/predict", json=SYNTHETIC)
    assert r.status_code == 200
    assert r.json() == {
        "predicted_mbps": 42.0,  # the stub's constant
        "elapsed_s": 2.009,  # latest TCPInfo.ElapsedTime, 2,009,000 µs
        "decision": None,
        "confidence": None,
        "expected_error": None,  # no results.json
        "bytes_saved_est": None,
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
        "expected_error": {"median_rel": 0.21, "source": "validation, T=1s"},
    }
    client = make_client(results)
    body = client.post("/predict", json=SYNTHETIC).json()
    assert body["model_version"] == results["model_version"]
    assert body["expected_error"] == results["expected_error"]
    assert client.get("/healthz").json()["model_version"] == results["model_version"]


def test_malformed_results_json_gives_nulls(make_client: Any) -> None:
    client = make_client({"model_version": 3, "expected_error": {"median_rel": "x"}})
    body = client.post("/predict", json=SYNTHETIC).json()
    assert body["model_version"] is None and body["expected_error"] is None


def test_example_synthetic(client: TestClient) -> None:
    r = client.post("/predict/example/synthetic")
    assert r.status_code == 200
    assert r.json() == client.post("/predict", json=SYNTHETIC).json()


@pytest.mark.parametrize("name", ["nope", "SYNTHETIC", "synthetic.json", "..%2Fdata"])
def test_unknown_example_404(client: TestClient, name: str) -> None:
    r = client.post(f"/predict/example/{name}")
    assert r.status_code == 404


def test_missing_model_fails_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATHTRACK_MODEL", "/nonexistent/model.onnx")
    with pytest.raises(FileNotFoundError, match="PATHTRACK_MODEL"):
        with TestClient(predict.app):
            pass


def test_invalid_example_fails_startup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "broken.json").write_text(json.dumps({"measurements": []}))
    monkeypatch.setenv("PATHTRACK_MODEL", str(STUB))
    monkeypatch.setenv("PATHTRACK_EXAMPLES", str(tmp_path))
    with pytest.raises(ValueError, match="invalid example"):
        with TestClient(predict.app):
            pass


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
    before = client.get("/metrics").text

    client.post("/predict", json=SYNTHETIC)
    client.post("/predict", json={})
    client.post("/predict/example/synthetic")
    r = client.get("/metrics")

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    after = r.text
    assert _sample(after, ok) == _sample(before, ok) + 1
    assert _sample(after, bad) == _sample(before, bad) + 1
    assert _sample(after, ex) == _sample(before, ex) + 1
    for name in ("pathtrack_inference_seconds", "pathtrack_predicted_mbps"):
        count = f"{name}_count"
        assert _sample(after, count) == _sample(before, count) + 2
    assert 'pathtrack_predicted_mbps_bucket{le="50.0"}' in after


# --- /docs ----------------------------------------------------------------------


def test_openapi_lists_endpoints_with_units(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) == {
        "/",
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
