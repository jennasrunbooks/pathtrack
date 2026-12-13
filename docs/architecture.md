# Architecture

How data becomes a served prediction. The spec's diagrams are in [product-spec.md §7](../product-spec.md#7-architecture-and-repo-layout).

> **Status:** skeleton. Plan line 14 fills it in; the sections below say which plan line delivers each part.

## Pipeline

Committed Parquet (`data/`) → `notebook.ipynb` (EDA, model comparison) and `train.py` (final model) → `models/model.onnx` + `models/feature_spec.json` + `web/results.json` → `predict.py`. Only `make extract` touches BigQuery, and only the maintainer runs it.

_TBD (plan line 14): diagram and the order of a full rebuild._

## Module boundaries

All shared code lives in `src/pathtrack/`, installed as an editable package by `uv sync`.

| Module | Owns | Doesn't do |
|---|---|---|
| `data.py` | loading Parquet, unit conversion (to s, ms, Mbps), filters | features, splits |
| `features.py` | the only feature code: cut at T, snapshot sequences (GRU), aggregates (XGBoost, MLP). NumPy only, so serving can import it | pandas, model code |
| `evaluation.py` | the only split and metric code: time split, ASN hold-out, median relative error by T | random splits |
| `models.py` | baselines, MLP and GRU definitions | training loops for serving |
| `extract.py` | `make extract`: dry run, byte cap, per-day pull | runs in CI or in the devcontainer |
| `checksums.py` | `make data`: writes and verifies `data/SHA256SUMS`. Standard library only, so it runs without the `train` group | reads Parquet contents |

_TBD (plan lines 4 and 5): public functions and their inputs and outputs, with units._

## Artifacts

| Artifact | Written by | Read by |
|---|---|---|
| `data/*.parquet`, `data/SHA256SUMS` | `make extract` (maintainer) | notebook, `train.py`, tests |
| `models/model.onnx` | `train.py` | `predict.py` |
| `models/feature_spec.json` | `train.py` | `predict.py` (feature order, standardization statistics) |
| `web/results.json` | `train.py` | `predict.py` (`expected_error`, `model_version`), `web/index.html` |

_TBD (plan line 9): schemas of `feature_spec.json` and `results.json`._

## Serving

One FastAPI app (`predict.py`) runs the model in ONNX Runtime. It loads the session once at startup and listens on `$PORT` (default 8080). Endpoints: `POST /predict`, `POST /predict/example/{name}`, `GET /`, `/healthz`, `/metrics`, `/docs`.

_TBD (plan line 10): request and response shapes, metrics._

## Deployment

One container image serves all three targets.

- **AWS Lambda (Must):** the image with the Lambda Web Adapter, in `us-east-1`, behind a Function URL (auth `NONE`, reserved concurrency 5). **CloudFront + ACM (Should)** serves it at `pathtrack.jennasrunbooks.com`. _TBD (plan line 12)._
- **kind + HPA (Should):** the Helm chart `helm/charts/pathtrack`, with metrics-server and kube-prometheus-stack, installed by `make deploy-kind`. _TBD (plan line 13)._
- **Local Docker:** `make docker-build docker-run`. _TBD (plan line 11)._

## CI

Path-aware GitHub Actions jobs (lint, test, docker, terraform, helm), gated by a single required `ci-ok` check. _TBD (plan line 3, issue #2): job list and triggers._
