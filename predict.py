"""PathTrack API: predict an ndt7 download test's final throughput from its start.

Endpoints (spec §6):

- ``POST /predict``: ndt7 server measurements received so far → predicted Mbps
- ``POST /predict/example/{name}``: the same, for a bundled file in ``examples/``
- ``GET /``: the results page, ``web/index.html``, which reads ``GET /results.json``
- ``GET /healthz``, ``GET /metrics`` (Prometheus), ``GET /docs`` (Swagger UI)

Two ONNX sessions are loaded once at startup: the regressor from
``models/model.onnx``, or from ``$PATHTRACK_MODEL`` (tests use the stub in
``tests/fixtures/``), and the early-stop classifier from ``models/stop.onnx``. Both
take the same input row, the ``aggregate`` vector ``train.py`` trained on:
``features_at`` + ``encode`` from :mod:`pathtrack.features`, with
``models/feature_spec.json``. ``expected_error`` and ``model_version`` come from
``web/results.json`` (``$PATHTRACK_RESULTS``) and are ``null`` without it.

**Which T a request uses** (spec §6): the largest T in {1, 2, 3} s at or before the
latest measurement; measurements after T are ignored. A request whose latest
measurement is under 1 s, or with fewer than 2 by T, gets a 422: the model was
never trained or scored on those.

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
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from pathtrack.data import snapshots_from_ndt7
from pathtrack.features import (
    MIN_SNAPSHOTS,
    T_VALUES,
    Excluded,
    Features,
    encode,
    features_at,
)

log = logging.getLogger("pathtrack.api")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.onnx"
FEATURE_SPEC_PATH = ROOT / "models" / "feature_spec.json"
STOP_MODEL_PATH = ROOT / "models" / "stop.onnx"
RESULTS_PATH = ROOT / "web" / "results.json"
INDEX_PATH = ROOT / "web" / "index.html"
EXAMPLES_DIR = ROOT / "examples"
EXAMPLE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
MAX_MEASUREMENTS = 1_000  # a full 10 s test sends well under 100

# "stop" from this confidence up. Chosen on validation (docs/decisions.md, Dec 21);
# a test checks it equals train.STOP_THRESHOLDS[0].
STOP_THRESHOLD = 0.49
# For bytes_saved_est: a full ndt7 test runs about 10 s, and M-Lab's early exit
# ends many fast ones at about 250 MB.
FULL_TEST_S = 10
EARLY_EXIT_BYTES = 250e6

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
                    "country": "US",
                    "measurements": [
                        {
                            "TCPInfo": {
                                "ElapsedTime": 512340,
                                "BytesAcked": 2210400,
                                "RTT": 29870,
                                "RTTVar": 2410,
                                "MinRTT": 24310,
                                "SndCwnd": 154,
                                "TotalRetrans": 0,
                                "BytesRetrans": 0,
                                "CAState": 0,
                                "RWndLimited": 0,
                                "SndBufLimited": 0,
                                "BusyTime": 538000,
                                "DeliveryRate": 6231900,
                            },
                            "BBRInfo": {"BW": 6402115, "MinRTT": 24310},
                        },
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
                        },
                    ],
                }
            ]
        },
    )

    country: str | None = Field(
        default=None,
        pattern=r"^[A-Z]{2}$",
        description=(
            "The client's country, as an ISO 3166-1 alpha-2 code such as US. "
            "Optional: ndt7 messages don't carry it. Without it, or for a country "
            "outside the 30 most common in training, the model uses 'other'."
        ),
    )
    measurements: list[Measurement] = Field(
        min_length=1,
        max_length=MAX_MEASUREMENTS,
        description=(
            "ndt7 messages in any order. The latest server measurement (TCPInfo) "
            "must be at 1 s or later, with at least 2 at or before the T used."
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
    T_s: float = Field(
        description=(
            "The cut the prediction uses, s: the largest of 1, 2 and 3 at or before "
            "elapsed_s. Later measurements are ignored."
        )
    )
    elapsed_s: float = Field(description="Time of the latest server measurement, s.")
    decision: Literal["stop", "continue"] = Field(
        description=(
            f"Early-stop advice: 'stop' if confidence is at least {STOP_THRESHOLD}, "
            "else 'continue'. At T_s = 3, 'continue' means let the test finish."
        )
    )
    confidence: float = Field(
        description=(
            "Estimated probability that predicted_mbps is within ±15% of the test's "
            "final speed, 0–1. It's about the prediction, not the decision: a low "
            "value means 'continue'."
        )
    )
    expected_error: ExpectedError | None = Field(
        default=None,
        description=(
            "The served model's validation error at T_s, from web/results.json; "
            "null if it's missing."
        ),
    )
    bytes_saved_est: int | None = Field(
        default=None,
        description=(
            "Rough, low-side estimate of the bytes saved by stopping now, bytes: "
            "what a 10 s test at predicted_mbps would send, capped at 250 MB, minus "
            "the latest BytesAcked. Some tests send well over 250 MB, so the total "
            "over many tests comes out too low. null when the decision is 'continue'."
        ),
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
    "ONNX Runtime inference latency per prediction (both models), seconds.",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0),
)
PREDICTED_MBPS = Histogram(
    "pathtrack_predicted_mbps",
    "Predicted mean throughput, Mbps.",
    buckets=(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000),
)
DECISIONS = Counter(
    "pathtrack_decisions_total",
    "Early-stop decisions, by value (stop or continue).",
    ["decision"],
)


# --- Models, results and examples, loaded once at startup --------------------------


@dataclass(frozen=True)
class Service:
    session: ort.InferenceSession
    input_name: str
    stop_session: ort.InferenceSession
    stop_input_name: str
    feature_spec: Mapping[str, Any]
    expected_error: dict[float, ExpectedError]  # by T, s
    model_version: str | None
    examples: dict[str, PredictRequest]


def load_model(path: Path) -> ort.InferenceSession:
    """An ONNX Runtime CPU session for ``path``; ``FileNotFoundError`` if absent."""
    if not path.is_file():
        raise FileNotFoundError(
            f"no model at {path}. `make train` writes models/model.onnx and "
            "models/stop.onnx; PATHTRACK_MODEL replaces the first, e.g. "
            "PATHTRACK_MODEL=tests/fixtures/stub_model.onnx"
        )
    # By default ONNX Runtime starts a thread per core, and they spin while waiting for
    # work. Each prediction is one row and takes under 1 ms, so that only burns CPU.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def load_feature_spec(path: Path, *sessions: ort.InferenceSession) -> dict[str, Any]:
    """``models/feature_spec.json``, checked against each model's input width.

    Raises ``ValueError`` if they disagree, so a model and spec from different
    training runs stop startup instead of failing on the first request.
    """
    spec = json.loads(path.read_text())
    n_features = len(spec["aggregate_features"])
    for session in sessions:
        shape = session.get_inputs()[0].shape
        if len(shape) != 2 or shape[1] != n_features:
            raise ValueError(
                f"the model {session.get_modelmeta().graph_name!r} takes input of "
                f"shape {shape}, but {path} has {n_features} aggregate features"
            )
    return spec


def load_results(path: Path) -> tuple[dict[float, ExpectedError], str | None]:
    """``(expected_error by T, model_version)`` from ``web/results.json``.

    Reads the top-level keys ``expected_error`` (keyed ``"1"``, ``"2"``, ``"3"``,
    each ``{"median_rel", "source"}``) and ``model_version`` (str). A missing or
    unreadable file, or an entry that's absent or malformed, leaves that value
    out (``null`` in responses); nothing is made up.
    """
    try:
        results = json.loads(path.read_text())
    except FileNotFoundError:
        log.info("no %s: expected_error and model_version are null", path)
        return {}, None
    except (OSError, ValueError) as e:
        log.warning(
            "can't read %s (%s): expected_error and model_version null", path, e
        )
        return {}, None
    if not isinstance(results, dict):
        return {}, None
    by_t = results.get("expected_error")
    expected: dict[float, ExpectedError] = {}
    for T in T_VALUES:
        entry = by_t.get(f"{T:g}") if isinstance(by_t, dict) else None
        try:
            expected[T] = ExpectedError.model_validate(entry)
        except ValidationError:
            log.warning("%s has no usable expected_error for T = %g s", path, T)
    version = results.get("model_version")
    return expected, version if isinstance(version, str) else None


def load_examples(directory: Path) -> dict[str, PredictRequest]:
    """Every ``examples/<name>.json``, validated as a :class:`PredictRequest`.

    Raises ``ValueError`` if a bundled example is invalid or too short to predict
    from, so a broken file stops startup instead of failing on a reviewer's first
    ``curl``.
    """
    examples: dict[str, PredictRequest] = {}
    for path in sorted(directory.glob("*.json")):
        if not EXAMPLE_NAME.fullmatch(path.stem):
            continue
        try:
            example = PredictRequest.model_validate_json(path.read_bytes())
            request_features(example)
        except ValueError as e:  # includes pydantic's ValidationError
            raise ValueError(f"invalid example {path}: {e}") from e
        examples[path.stem] = example
    return examples


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    session = load_model(_env_path("PATHTRACK_MODEL", MODEL_PATH))
    stop_session = load_model(STOP_MODEL_PATH)
    expected, version = load_results(_env_path("PATHTRACK_RESULTS", RESULTS_PATH))
    app.state.service = Service(
        session=session,
        input_name=session.get_inputs()[0].name,
        stop_session=stop_session,
        stop_input_name=stop_session.get_inputs()[0].name,
        feature_spec=load_feature_spec(FEATURE_SPEC_PATH, session, stop_session),
        expected_error=expected,
        model_version=version,
        examples=load_examples(_env_path("PATHTRACK_EXAMPLES", EXAMPLES_DIR)),
    )
    yield


# --- Prediction ---------------------------------------------------------------------


class NotPredictable(ValueError):
    """A valid request the model can't answer: too early, or too few snapshots."""


def request_features(request: PredictRequest) -> tuple[Features, float, int]:
    """``(features at the request's T, elapsed s, bytes acknowledged)``.

    The last two are the latest measurement's, which can be after T; they're for
    the response and never model inputs.

    T is the largest of ``T_VALUES`` at or before the latest measurement;
    ``features_at`` drops everything after it. Raises :class:`NotPredictable`
    under the training exclusions (spec §3.4): nothing at 1 s or later, or fewer
    than 2 snapshots at or before T.
    """
    snapshots = snapshots_from_ndt7(
        m.model_dump(exclude_none=True) for m in request.measurements
    )
    elapsed_s = float(snapshots["t_s"][-1])
    if elapsed_s < min(T_VALUES):
        raise NotPredictable(
            f"the latest server measurement is at {elapsed_s:g} s; a prediction "
            f"needs one at {min(T_VALUES):g} s or later"
        )
    T = max(t for t in T_VALUES if t <= elapsed_s)
    features = features_at(snapshots, T)
    if isinstance(features, Excluded):
        raise NotPredictable(
            f"only {features.n_snapshots} server measurement(s) at or before "
            f"T = {T:g} s; a prediction needs at least {MIN_SNAPSHOTS}"
        )
    return features, elapsed_s, int(snapshots["bytes_acked"][-1])


def model_input(
    features: Features, country: str | None, spec: Mapping[str, Any]
) -> np.ndarray:
    """The model's input: float32 ``(1, n)``, as ``train.design`` builds each row."""
    _, aggregate = encode(features, country, spec)
    return np.asarray([aggregate], dtype=np.float32)


def stop_advice(
    confidence: float, mbps: float, bytes_acked: int
) -> tuple[Literal["stop", "continue"], int | None]:
    """``(decision, bytes_saved_est)`` for one prediction.

    ``confidence`` is P(error within ±15%), ``mbps`` the predicted final Mbps and
    ``bytes_acked`` the bytes acknowledged so far. The bytes are ``None`` for
    ``"continue"`` and never negative.
    """
    if confidence < STOP_THRESHOLD:
        return "continue", None
    full_test = min(mbps * 1e6 / 8 * FULL_TEST_S, EARLY_EXIT_BYTES)
    return "stop", max(round(full_test) - bytes_acked, 0)


def predict_one(service: Service, request: PredictRequest) -> PredictResponse:
    """Run both models on one request: Mbps (``exp`` of the log-Mbps output) and
    the early-stop decision.

    A request the model can't answer becomes a 422 in the same format as any
    other validation error.
    """
    try:
        features, elapsed_s, bytes_acked = request_features(request)
    except NotPredictable as e:
        raise RequestValidationError(
            [
                {
                    "type": "not_predictable",
                    "loc": ("body", "measurements"),
                    "msg": str(e),
                    "input": None,
                }
            ]
        ) from e
    x = model_input(features, request.country, service.feature_spec)
    start = time.perf_counter()
    outputs = service.session.run(None, {service.input_name: x})
    stop_outputs = service.stop_session.run(
        ["probabilities"], {service.stop_input_name: x}
    )
    INFERENCE_SECONDS.observe(time.perf_counter() - start)

    mbps = math.exp(float(np.asarray(outputs[0]).reshape(-1)[0]))
    PREDICTED_MBPS.observe(mbps)
    # Column 1 is P(error within ±15%). Not rounded, so a response never shows a
    # confidence on the other side of the threshold from its decision.
    confidence = float(np.asarray(stop_outputs[0])[0, 1])
    decision, bytes_saved = stop_advice(confidence, mbps, bytes_acked)
    DECISIONS.labels(decision=decision).inc()
    return PredictResponse(
        predicted_mbps=round(mbps, 2),
        T_s=features.T,
        elapsed_s=elapsed_s,
        decision=decision,
        confidence=confidence,
        expected_error=service.expected_error.get(features.T),
        bytes_saved_est=bytes_saved,
        model_version=service.model_version,
    )


# --- App ----------------------------------------------------------------------------

app = FastAPI(
    title="PathTrack",
    summary="Predict an ndt7 speed test's final throughput from its first seconds.",
    description=(
        "Post the ndt7 server measurements a download test has produced so far "
        "(TCPInfo and BBRInfo blocks, in M-Lab's units: µs, bytes, bytes/s) and get "
        "the test's predicted mean throughput in Mbps.\n\n"
        "**When:** the prediction uses the first T seconds, where T is the largest "
        "of 1, 2 and 3 s at or before the latest measurement. Before 1 s, or with "
        "fewer than 2 measurements by T, the answer is a 422.\n\n"
        "**Stop or continue:** `decision` says whether the prediction is likely "
        "enough to be within ±15% of the final speed to end the test now.\n\n"
        "**Which fields:** the full `TCP_INFO` an M-Lab ndt7 server sends. That is "
        "more than the example in the ndt7 protocol spec shows: `SndCwnd`, "
        "`TotalRetrans`, `CAState` and `DeliveryRate` are also required. "
        "`BBRInfo` and `country` are optional. Tested against the spec's "
        "documented message shape and archived M-Lab measurements, not a live "
        "ndt7 client.\n\n"
        "Trained on "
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
    """Liveness and readiness: the models are loaded."""
    return Health(model_version=_service(request).model_version)


@app.get("/metrics", tags=["ops"], response_class=Response)
def metrics() -> Response:
    """Prometheus metrics: requests, inference latency, predicted Mbps, decisions."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", response_class=FileResponse, tags=["ops"])
def index() -> FileResponse:
    """The results page: median relative error by T, and the three examples."""
    return FileResponse(INDEX_PATH, media_type="text/html")


@app.get(
    "/results.json",
    response_class=FileResponse,
    tags=["ops"],
    responses={404: {"description": "The service has no results file."}},
)
def results_json() -> FileResponse:
    """Every offline result, as ``train.py`` wrote it. Errors are fractions."""
    path = _env_path("PATHTRACK_RESULTS", RESULTS_PATH)
    if not path.is_file():
        raise HTTPException(404, "no results.json")
    return FileResponse(path, media_type="application/json")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
