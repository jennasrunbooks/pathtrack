"""PathTrack API: predict an ndt7 download test's final throughput from its start.

Endpoints (spec §6):

- ``POST /predict``: ndt7 server measurements received so far → predicted Mbps
- ``POST /predict/example/{name}``: the same, for a bundled file in ``examples/``
- ``GET /``: placeholder page (the results page arrives with plan line 14)
- ``GET /healthz``, ``GET /metrics`` (Prometheus), ``GET /docs`` (Swagger UI)

The ONNX session is loaded once at startup from ``models/model.onnx``, or from
``$PATHTRACK_MODEL``. ``expected_error`` and ``model_version`` come from
``web/results.json`` (``$PATHTRACK_RESULTS``) and are ``null`` without it.

**Skeleton (issue #8).** Until plan line 9 ships the trained model, the model is
the stub ``tests/fixtures/stub_model.onnx``, and :func:`model_input` passes it the
last snapshot instead of features. Run locally with:

    PATHTRACK_MODEL=tests/fixtures/stub_model.onnx make serve

Runtime dependencies only: no torch, xgboost, scikit-learn, pandas, mlflow or
onnx (``tests/test_api.py`` checks the imports).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi import Path as PathParam
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from pathtrack.data import snapshots_from_ndt7
from pathtrack.features import SNAPSHOT_FIELDS, Snapshots

log = logging.getLogger("pathtrack.api")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.onnx"
RESULTS_PATH = ROOT / "web" / "results.json"
EXAMPLES_DIR = ROOT / "examples"
EXAMPLE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
MAX_MEASUREMENTS = 1_000  # a full 10 s test sends well under 100

# ndt7 sends Linux tcp_info / bbr_info counters as unsigned integers. Values above
# int64 can't be converted (snapshots_from_ndt7 uses int64), so they're rejected.
UINT32_MAX = 2**32 - 1
INT64_MAX = 2**63 - 1


# --- Request models: the ndt7 measurement JSON ------------------------------------
# Field names and units follow the ndt7 protocol (m-lab/ndt-server, spec/ndt7-
# protocol.md) and the Linux tcp_info fields it copies (m-lab/tcp-info). Every
# counter is a strict non-negative integer: no floats, strings or booleans, so a
# value is never coerced silently (QA note on #21).


def _uint(description: str, le: int = INT64_MAX) -> Any:
    return Field(description=description, strict=True, ge=0, le=le)


class TCPInfoBlock(BaseModel):
    """The server's ``TCP_INFO`` for the test connection at one moment."""

    model_config = ConfigDict(extra="ignore")

    ElapsedTime: int = _uint("Time since the test started, µs.")
    BytesAcked: int = _uint("Bytes the client has acknowledged so far, bytes.")
    RTT: int = _uint("Smoothed round-trip time, µs.", UINT32_MAX)
    RTTVar: int = _uint("Round-trip time variation, µs.", UINT32_MAX)
    MinRTT: int = _uint(
        "Minimum round-trip time seen, µs. 4294967295 (2³² − 1) means no RTT "
        "sample yet and is treated as missing.",
        UINT32_MAX,
    )
    SndCwnd: int = _uint("Congestion window, packets.", UINT32_MAX)
    TotalRetrans: int = _uint(
        "Retransmitted segments so far (cumulative), packets.", UINT32_MAX
    )
    BytesRetrans: int = _uint("Retransmitted bytes so far (cumulative), bytes.")
    CAState: int = Field(
        description=(
            "Congestion-avoidance state: 0 Open, 1 Disorder, 2 CWR, 3 Recovery, 4 Loss."
        ),
        strict=True,
        ge=0,
        le=4,
    )
    RWndLimited: int = _uint(
        "Time limited by the client's receive window so far (cumulative), µs."
    )
    SndBufLimited: int = _uint(
        "Time limited by the server's send buffer so far (cumulative), µs."
    )
    BusyTime: int = _uint("Time with data in flight (cumulative), µs.")
    DeliveryRate: int = _uint("The kernel's delivery-rate estimate, bytes/s.")


class BBRInfoBlock(BaseModel):
    """The server's BBR congestion-control estimates at the same moment."""

    model_config = ConfigDict(extra="ignore")

    BW: int = _uint(
        "BBR's bottleneck-bandwidth estimate, bytes/s (not bits/s). 0 means no "
        "estimate yet."
    )
    MinRTT: int = _uint(
        "BBR's minimum round-trip time estimate, µs. 4294967295 means none yet.",
        UINT32_MAX,
    )


class Measurement(BaseModel):
    """One ndt7 message, as the client received it.

    Server measurements carry ``TCPInfo`` (and ``BBRInfo`` when the server runs
    BBR). Messages without ``TCPInfo``, such as the client's own ``AppInfo``, are
    accepted and skipped; other fields (``ConnectionInfo``, ``Origin``, ``Test``,
    ``AppInfo``) are ignored, so a client can post messages as they arrive.
    """

    model_config = ConfigDict(extra="ignore")

    TCPInfo: TCPInfoBlock | None = Field(
        default=None, description="Server TCP_INFO; null or absent → skipped."
    )
    BBRInfo: BBRInfoBlock | None = Field(
        default=None, description="BBR estimates; absent → counted as 0 (missing)."
    )


class PredictRequest(BaseModel):
    """The ndt7 measurements a client has received so far in a download test."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [
                {
                    "measurements": [
                        {
                            "TCPInfo": {
                                "ElapsedTime": 1004211,
                                "BytesAcked": 5523480,
                                "RTT": 31250,
                                "RTTVar": 1875,
                                "MinRTT": 24310,
                                "SndCwnd": 168,
                                "TotalRetrans": 0,
                                "BytesRetrans": 0,
                                "CAState": 0,
                                "RWndLimited": 0,
                                "SndBufLimited": 0,
                                "BusyTime": 1031000,
                                "DeliveryRate": 6604125,
                            },
                            "BBRInfo": {"BW": 6748301, "MinRTT": 24310},
                        }
                    ]
                }
            ]
        },
    )

    measurements: list[Measurement] = Field(
        min_length=1,
        max_length=MAX_MEASUREMENTS,
        description=(
            "ndt7 messages in any order; at least one must be a server measurement "
            "with TCPInfo."
        ),
    )

    @model_validator(mode="after")
    def _has_server_measurement(self) -> PredictRequest:
        if not any(m.TCPInfo is not None for m in self.measurements):
            raise ValueError("no server measurement: no message has TCPInfo")
        return self


# --- Response models ----------------------------------------------------------------


class ExpectedError(BaseModel):
    """How wrong the model usually is, measured offline."""

    median_rel: float = Field(
        description="Median relative error |pred − true| / true, fraction."
    )
    source: str = Field(description="Where it was measured, e.g. 'validation, T=1s'.")


class PredictResponse(BaseModel):
    """A throughput prediction (spec §6)."""

    predicted_mbps: float = Field(
        description="Predicted mean throughput of the whole test, Mbps."
    )
    elapsed_s: float = Field(
        description="Time of the latest server measurement used, s."
    )
    decision: Literal["stop", "continue"] | None = Field(
        default=None, description="Early-stop advice; null until that head exists."
    )
    confidence: float | None = Field(
        default=None,
        description="Confidence in the decision, 0–1; null until that head exists.",
    )
    expected_error: ExpectedError | None = Field(
        default=None, description="From web/results.json; null if it's missing."
    )
    bytes_saved_est: int | None = Field(
        default=None,
        description="Bytes saved by stopping now, bytes; null in the skeleton.",
    )
    model_version: str | None = Field(
        default=None, description="From web/results.json; null if it's missing."
    )


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    model_version: str | None = Field(
        default=None, description="From web/results.json; null if it's missing."
    )


# --- Prometheus metrics -----------------------------------------------------------

REQUESTS = Counter(
    "pathtrack_predict_requests_total",
    "Prediction requests, by route and HTTP status.",
    ["route", "status"],
)
INFERENCE_SECONDS = Histogram(
    "pathtrack_inference_seconds",
    "ONNX Runtime inference latency, seconds.",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0),
)
PREDICTED_MBPS = Histogram(
    "pathtrack_predicted_mbps",
    "Predicted mean throughput, Mbps.",
    buckets=(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000),
)


# --- Model, results and examples, loaded once at startup --------------------------


@dataclass(frozen=True)
class Service:
    session: ort.InferenceSession
    input_name: str
    expected_error: ExpectedError | None
    model_version: str | None
    examples: dict[str, PredictRequest]


def load_model(path: Path) -> ort.InferenceSession:
    """An ONNX Runtime CPU session for ``path``; ``FileNotFoundError`` if absent."""
    if not path.is_file():
        raise FileNotFoundError(
            f"no model at {path}. Train one (plan line 9) or set PATHTRACK_MODEL, "
            "e.g. PATHTRACK_MODEL=tests/fixtures/stub_model.onnx"
        )
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def load_results(path: Path) -> tuple[ExpectedError | None, str | None]:
    """``(expected_error, model_version)`` from ``web/results.json``.

    Reads the top-level keys ``expected_error`` (``{"median_rel", "source"}``) and
    ``model_version`` (str). A missing or unreadable file, or a key that's absent
    or malformed, gives ``None`` for that value; nothing is made up.
    """
    try:
        results = json.loads(path.read_text())
    except FileNotFoundError:
        log.info("no %s: expected_error and model_version are null", path)
        return None, None
    except (OSError, ValueError) as e:
        log.warning(
            "can't read %s (%s): expected_error and model_version null", path, e
        )
        return None, None
    if not isinstance(results, dict):
        return None, None
    try:
        expected = ExpectedError.model_validate(results.get("expected_error"))
    except ValidationError:
        expected = None
    version = results.get("model_version")
    return expected, version if isinstance(version, str) else None


def load_examples(directory: Path) -> dict[str, PredictRequest]:
    """Every ``examples/<name>.json``, validated as a :class:`PredictRequest`.

    Raises ``ValueError`` if a bundled example is invalid, so a broken file stops
    startup instead of failing on a reviewer's first ``curl``.
    """
    examples: dict[str, PredictRequest] = {}
    for path in sorted(directory.glob("*.json")):
        if not EXAMPLE_NAME.fullmatch(path.stem):
            continue
        try:
            examples[path.stem] = PredictRequest.model_validate_json(path.read_bytes())
        except ValidationError as e:
            raise ValueError(f"invalid example {path}: {e}") from e
    return examples


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    session = load_model(_env_path("PATHTRACK_MODEL", MODEL_PATH))
    expected, version = load_results(_env_path("PATHTRACK_RESULTS", RESULTS_PATH))
    app.state.service = Service(
        session=session,
        input_name=session.get_inputs()[0].name,
        expected_error=expected,
        model_version=version,
        examples=load_examples(_env_path("PATHTRACK_EXAMPLES", EXAMPLES_DIR)),
    )
    yield


# --- Prediction ---------------------------------------------------------------------


def model_input(snapshots: Snapshots) -> np.ndarray:
    """The stub model's input: float32 ``(1, 15)``, the last snapshot's values.

    Columns follow ``SNAPSHOT_FIELDS`` in canonical units (s, ms, Mbps, bytes).
    Skeleton only: plan line 10 replaces this with ``features_at`` + ``encode``
    from :mod:`pathtrack.features` once the trained model exists.
    """
    last = [snapshots[name][-1] for name in SNAPSHOT_FIELDS]
    return np.asarray([last], dtype=np.float32)


def predict_one(service: Service, request: PredictRequest) -> PredictResponse:
    """Run the model on one request; Mbps out, as ``exp`` of its log-Mbps output."""
    snapshots = snapshots_from_ndt7(
        m.model_dump(exclude_none=True) for m in request.measurements
    )
    x = model_input(snapshots)
    start = time.perf_counter()
    outputs = service.session.run(None, {service.input_name: x})
    INFERENCE_SECONDS.observe(time.perf_counter() - start)

    mbps = math.exp(float(np.asarray(outputs[0]).reshape(-1)[0]))
    PREDICTED_MBPS.observe(mbps)
    return PredictResponse(
        predicted_mbps=round(mbps, 2),
        elapsed_s=float(snapshots["t_s"][-1]),
        expected_error=service.expected_error,
        model_version=service.model_version,
    )


# --- App ----------------------------------------------------------------------------

app = FastAPI(
    title="PathTrack",
    summary="Predict an ndt7 speed test's final throughput from its first seconds.",
    description=(
        "Post the ndt7 server measurements a download test has produced so far "
        "(TCPInfo and BBRInfo blocks, in M-Lab's units: µs, bytes, bytes/s) and get "
        "the test's predicted mean throughput in Mbps. Trained on "
        "*The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22* (CC0)."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def count_predictions(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Count every ``/predict*`` request by route template and status code."""
    response = await call_next(request)
    if request.url.path.startswith("/predict"):
        route = request.scope.get("route")
        REQUESTS.labels(
            route=getattr(route, "path", "unmatched"), status=str(response.status_code)
        ).inc()
    return response


def _service(request: Request) -> Service:
    return request.app.state.service


@app.post("/predict", response_model=PredictResponse, tags=["predict"])
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    """Predict the test's final mean throughput from the measurements so far."""
    return predict_one(_service(request), body)


@app.post(
    "/predict/example/{name}",
    response_model=PredictResponse,
    tags=["predict"],
    responses={404: {"description": "No bundled example with that name."}},
)
def predict_example(
    name: Annotated[
        str, PathParam(description="Example name: a file in examples/, without .json.")
    ],
    request: Request,
) -> PredictResponse:
    """Run a bundled example from ``examples/`` (no request body needed)."""
    service = _service(request)
    example = service.examples.get(name)
    if example is None:
        known = ", ".join(sorted(service.examples)) or "none"
        raise HTTPException(404, f"no example {name!r}; known: {known}")
    return predict_one(service, example)


@app.get("/healthz", response_model=Health, tags=["ops"])
def healthz(request: Request) -> Health:
    """Liveness and readiness: the model is loaded."""
    return Health(model_version=_service(request).model_version)


@app.get("/metrics", tags=["ops"], response_class=Response)
def metrics() -> Response:
    """Prometheus metrics: request count, inference latency, predicted Mbps."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


PLACEHOLDER_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>PathTrack</title></head>
<body>
<h1>PathTrack</h1>
<p>Predicts an ndt7 download test's final throughput from its first seconds.
The results page is coming (plan line 14).</p>
<ul>
<li><a href="/docs">API docs</a></li>
<li><code>curl -X POST /predict/example/synthetic</code></li>
</ul>
<p>Data: <em>The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22</em> (CC0).</p>
</body></html>
"""


@app.get("/", response_class=HTMLResponse, tags=["ops"])
def index() -> str:
    """Placeholder page until the results page (plan line 14)."""
    return PLACEHOLDER_PAGE


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
