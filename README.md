# PathTrack

[![CI](https://github.com/jennasrunbooks/pathtrack/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/jennasrunbooks/pathtrack/actions/workflows/ci.yaml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

PathTrack watches the first second of an internet speed test and predicts its final throughput, letting the test stop early and save most of the bytes it would have sent.

Live API: **https://pathtrack.jennasrunbooks.com** (API docs at [`/docs`](https://pathtrack.jennasrunbooks.com/docs)) _TBD (plan line 12)_

Reviewing for the [2026 ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) course? Start with [REVIEWING.md](REVIEWING.md). It has a one-command demo and a 10-minute path.

> **Draft.** Sections marked _TBD_ are filled in as the plan lines in [product-spec.md](product-spec.md) complete. Final numbers come from the fresh-clone run on Jan 3.

---

## Problem

A speed test runs for about 10 seconds and sends as much data as the connection can carry: hundreds of megabytes on a fast line. M-Lab alone runs millions of these a day. Most of that traffic only confirms what the first second already hinted at.

Stopping early is easy; stopping early **and still being right** is the hard part. In the first second, TCP is still ramping up (slow start, BBR's startup phase), and the throughput measured up to that point badly underestimates the final number. On M-Lab data, "throughput so far" is off by a median of **48% at 1 s**, 25% at 2 s and 16% at 3 s.

PathTrack learns the gap. From only the first *T* seconds of the server's TCP and BBR state (T = 1, 2 or 3 s), it predicts the test's final mean throughput.

## How it's used

1. **A speed test starts.** The server sends the client a measurement about twice a second: bytes delivered, round-trip time, congestion window, BBR's bandwidth estimate.
2. **After T seconds, the client (or the server) posts those measurements to `POST /predict`.** The request body is the same JSON the ndt7 protocol already sends, so no new instrumentation is needed.
3. **PathTrack replies** with the predicted final throughput and the error to expect at that T, measured on held-out data. _(Should-tier: a `stop` / `continue` decision.)_
4. **The client stops the test** once the prediction is good enough for its purpose, saving the remaining bytes and seconds.

**Who it's for:**
- **Network performance engineers** running speed tests (M-Lab clients, ISP and app speed tests): lower data cost and shorter tests.
- **Platform and SRE teams** running synthetic network probes between regions or out to the internet: cheaper, more frequent path checks.

**What it doesn't claim:** to match published research. TurboTest (NSDI 2026) solves the same problem with finer-grained data and 800k training tests; see [Compared with TurboTest](#compared-with-turbotest) for how the setups differ.

## Data

**What a test is.** In an M-Lab speed test, one of M-Lab's servers sends data to the user over a single TCP connection for about 10 seconds, much like an `iperf` run. While it sends, the server snapshots the connection's kernel state about four times a second: what `ss -ti` would show (bytes acknowledged, RTT, congestion window, retransmissions, BBR's bandwidth estimate). M-Lab publishes every test, its snapshots and its final average speed in BigQuery, about 6 million rows a day. PathTrack's inputs are a test's first 1–3 seconds of snapshots; the answer it learns to predict is the final average speed.

**M-Lab NDT** (ndt7 protocol), download tests from Oct 26–Nov 22, 2026, from M-Lab's public BigQuery dataset (`measurement-lab.ndt.ndt7`). Licensed **CC0 1.0**.

- **Per test:** the final mean throughput (the target), the client's country and network (ASN), and the server's measurements during the test.
- **Per measurement:** time since the start, bytes acknowledged, RTT, congestion window, retransmissions, how much of the time the client's receive window or the server's send buffer was the limit, and BBR's bandwidth estimate.
- **Filters:** download tests that ran their full length or ended at M-Lab's 250 MB early exit. Tests cut short by the client are dropped, because they have no real final throughput. Only the first 3 seconds of measurements are kept.

**What's in this repo:**
- **[`data/`](data/):** the extracted tests and measurements as Parquet, with `SHA256SUMS`. They're committed, so the notebook and `train.py` run without BigQuery. Citation and license: [`ATTRIBUTION.md`](data/ATTRIBUTION.md).
- **The query** is [`sql/extract.sql`](sql/extract.sql). [`data/README.md`](data/README.md) explains step by step how the files are built, and what every column means. Rebuilding them needs a Google account in M-Lab's Discuss group; reviewers don't need to.

## Approach

**Features.** The measurements arrive unevenly spaced (median gap about 300 ms), so PathTrack doesn't resample them onto a grid. The neural network reads the raw sequence with the time gap as an input. The other models read summary features at T: the latest values, slopes and maxima of throughput and BBR's estimate, plus the country. Nothing after T is ever used. Details: [docs/architecture.md](docs/architecture.md).

**Models,** all compared on the same validation week and each tuned:
- **baselines:** "throughput so far", and BBR's own bandwidth estimate
- **ridge regression** and **XGBoost** on the summary features
- **neural networks (PyTorch):** an MLP on the summary features, and a GRU on the measurement sequence, each with and without dropout and an extra inner layer, tuned on learning rate, dropout rate and layer size

The served model is whichever has the lowest validation error at T = 1 s. It's exported to ONNX, so the service runs ONNX Runtime and doesn't need PyTorch.

**Evaluation.** The target is modeled on a log scale (throughput is heavy-tailed). The headline metric is **median relative error** at each T. Splits:
- **by time:** train Oct 26–Nov 8, validate Nov 9–15, test Nov 16–22, as in deployment (learn from the past, predict the future)
- **by network:** 10% of networks (ASNs) are held out entirely, to test networks the model has never seen

Never a random split: tests from the same network and server are correlated, so a random split would leak.

## EDA highlights

_TBD (plan line 6)._ Planned:
- **The target:** heavy-tailed (go/no-go sample: p10 / p50 / p90 / p99 = 1.1 / 23.8 / 208 / 766 Mbps), hence the log scale.
- **Measurement cadence:** about 2.3 per second, unevenly spaced; how many tests have enough measurements at each T.
- **Short tests:** 42.5% of the go/no-go sample ended before 9 s, but only about 1 in 8 of those was the 250 MB early exit.
- **What limits a test:** the network, the client's receive window, or the server's send buffer.
- **Feature importance.**

## Results

_TBD (plan lines 7–9)._ Median relative error on the test week, and on networks never seen in training:

| Model | T = 1 s | T = 2 s | T = 3 s | Unseen networks, T = 1 s |
|---|---|---|---|---|
| Baseline: throughput so far | _TBD_ (go/no-go: 48%) | _TBD_ (25%) | _TBD_ (16%) | _TBD_ |
| Baseline: BBR estimate | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Ridge regression | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| XGBoost | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| MLP | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| GRU | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Served model** | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

**Also reported:** error by throughput range and by country; share of tests with too few measurements at each T; the share of a full test's bytes sent by T seconds.

### Compared with TurboTest

TurboTest (NSDI 2026) reports about **92% of bytes saved at 19% median relative error**. It doesn't predict at a fixed T: a second model decides, test by test, when to stop, and the error is measured wherever it stopped. That's why it isn't a row in the table above.

The fair comparison is bytes saved against error:

| | Data | Training tests | When it stops | Bytes saved | Median error |
|---|---|---|---|---|---|
| TurboTest | raw TCP_INFO, 100 ms windows | about 800k | adaptive | about 92% | 19% |
| PathTrack early-stop head | public `ndt7` table, about 430 ms | about 110k | adaptive | _TBD_ | _TBD_ |

_TBD (plan line 8, Should tier)._ If the early-stop head isn't built, this section keeps TurboTest's numbers and the differences, with no like-for-like PathTrack figure.

## Setup

You need **[uv](https://docs.astral.sh/uv/getting-started/installation/)**. It installs Python 3.12 if you don't have it, then creates the virtual environment from the locked dependencies.

```bash
git clone https://github.com/jennasrunbooks/pathtrack.git
cd pathtrack
uv sync --group train        # creates .venv; the train group adds PyTorch (CPU), XGBoost, Jupyter
```

**Running commands:** prefix them with `uv run` (as below), or activate the environment first with `source .venv/bin/activate`.

## Run it

```bash
make data                                # verifies the committed data against SHA256SUMS
uv run jupyter lab notebook.ipynb        # EDA, baselines, models, tuning
uv run python train.py                   # trains + exports: models/model.onnx, web/results.json
uv run uvicorn predict:app --port 8080   # serves the API: http://localhost:8080/docs
uv run pytest                            # tests
```

**Example requests** (from a second terminal):

```bash
curl -s localhost:8080/healthz

# A bundled example test, no payload needed (fast, slow or lossy):
curl -s -X POST localhost:8080/predict/example/fast | uv run python -m json.tool

# Your own measurements, in the ndt7 JSON shape:
curl -s -X POST localhost:8080/predict -H 'Content-Type: application/json' \
     -d @examples/fast.json | uv run python -m json.tool
```

The response for `fast`:

```json
{
  "predicted_mbps": 404.53,
  "T_s": 2.0,
  "elapsed_s": 2.819829,
  "decision": "stop",
  "confidence": 0.8978592157363892,
  "expected_error": {"median_rel": 0.125494, "source": "validation, T=2s"},
  "bytes_saved_est": 113410373,
  "model_version": "2026.12.22-xgb-c7c641"
}
```

`confidence` is the estimated probability that the prediction is within ±15% of the final speed. `decision` is `"stop"` when that's at least 0.49, else `"continue"`. `bytes_saved_est` is a rough, low-side estimate, and `null` for `"continue"`.

`examples/README.md` gives each example's real final throughput, so you can check the prediction. To call the live service, replace `localhost:8080` with `https://pathtrack.jennasrunbooks.com`.

## Docker

```bash
docker build -t pathtrack .
docker run --rm -p 8080:8080 pathtrack
```

From a second terminal:

```bash
curl -s localhost:8080/healthz
curl -s -X POST localhost:8080/predict/example/fast
```

Or open http://localhost:8080/docs. `make docker-build docker-run` does the same build and run. The [Dockerfile](Dockerfile) installs only the runtime dependencies (no PyTorch, XGBoost or pandas), and the same image runs on Lambda and Kubernetes.

## Deploy

### AWS Lambda (the live API)

The service runs as a container image on AWS Lambda in `us-east-1`, behind a Lambda Function URL, with CloudFront serving it at `https://pathtrack.jennasrunbooks.com`. The first request after a quiet period is a cold start and takes a few seconds.

**Code:** [`terraform/`](terraform/) (Terraform: ECR repository, Lambda function, Function URL, CloudFront distribution and certificate, log group, budget alert; resource names start with `pt-`). **Commands**, with `.env` filled in and the state bucket created ([full steps](terraform/README.md)):

```bash
make tf-init
make tf-plan tf-apply                   # first time only: ECR repository and budget
make ecr-push                           # builds the image, pushes it and prints its tag
make tf-plan tf-apply IMAGE_TAG=<tag>   # Lambda function and its public URL
```

### Kubernetes (kind, with autoscaling)

_TBD (plan line 13)._ The same image as a Helm chart ([`helm/charts/pathtrack`](helm/charts/pathtrack)) on a local kind cluster: Deployment, Service, a HorizontalPodAutoscaler, probes and resource limits, with metrics-server for the autoscaler, and Prometheus and Grafana from kube-prometheus-stack ([`helm/values/`](helm/values/)). `make deploy-kind` installs all three with plain Helm, at pinned versions. A load test shows the autoscaler adding pods.

```bash
make kind-up deploy-kind loadtest
```

**Screenshots** of both deployments in use: [docs/images/](docs/images/) (_TBD_).

## Repository layout

```text
notebook.ipynb   train.py   predict.py   Dockerfile   Makefile
pyproject.toml   uv.lock    .python-version
sql/             BigQuery extract (M-Lab)
src/pathtrack/   shared data, feature, split and model code (used by training and serving)
data/            committed Parquet + checksums + attribution
models/          model.onnx + feature spec
examples/        bundled ndt7 measurements for /predict/example
web/             results page served at /
terraform/       Terraform for Lambda
helm/            Helm chart + values for Kubernetes
tests/           feature parity, ONNX parity, split leakage, API tests
docs/            architecture, decisions, screenshots
spike/           the go/no-go check
```

More: [docs/architecture.md](docs/architecture.md) covers how the pieces fit, and [product-spec.md](product-spec.md) covers scope and plan.

## Rubric map

| Criterion | Where |
|---|---|
| Problem description | [Problem](#problem), [How it's used](#how-its-used) |
| EDA | [notebook.ipynb](notebook.ipynb) §2, [EDA highlights](#eda-highlights) |
| Model training | [notebook.ipynb](notebook.ipynb) §3–4 (incl. neural-network variations and tuning), [Results](#results) |
| Exporting notebook to script | [train.py](train.py) |
| Reproducibility | Committed [data](data/) + checksums, [Setup](#setup), [Run it](#run-it) |
| Model deployment | [predict.py](predict.py) (FastAPI) |
| Dependency and environment management | [pyproject.toml](pyproject.toml), [uv.lock](uv.lock), [Setup](#setup) |
| Containerization | [Dockerfile](Dockerfile), [Docker](#docker) |
| Cloud deployment | [terraform/](terraform/), [Deploy](#deploy), live URL, [screenshots](docs/images/) |

## License and credit

- **Code:** [Apache-2.0](LICENSE).
- **Data:** *The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22.* https://measurementlab.net/tests/ndt. Released by Measurement Lab under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). See [ATTRIBUTION.md](data/ATTRIBUTION.md).
- **Related work:** Manda et al., *TurboTest: Learning When Less is Enough through Early Termination of Internet Speed Tests*, NSDI 2026. Cited for comparison; no code or data from it is used.
