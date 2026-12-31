# PathTrack

[![CI](https://github.com/jennasrunbooks/pathtrack/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/jennasrunbooks/pathtrack/actions/workflows/ci.yaml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

PathTrack watches the first 1–3 seconds of an internet speed test, predicts its final throughput, and says whether the test can stop early.

After 1 second, its median error is **21%**, against 37% for simply reading off the throughput so far. After 2 seconds it's 13% against 20%. Following its stop advice saves 76% of the data, though about a third of those stops are more than 15% off. (Test week, Nov 16–22, 2026.)

**Live:** https://pathtrack.jennasrunbooks.com, with API docs at [`/docs`](https://pathtrack.jennasrunbooks.com/docs). Try it:

```bash
curl -s -X POST https://pathtrack.jennasrunbooks.com/predict/example/fast
```

Reviewing for the [2026 ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) course? Start with [REVIEWING.md](REVIEWING.md). It has a one-command demo and a 5-minute path.

**Read more:** [An XGBoost Model on AWS Lambda Without XGBoost: ONNX on arm64](https://blog.jennasrunbooks.com/an-xgboost-model-on-aws-lambda-without-xgboost-onnx-on-arm64), a blog post on how the model is exported, checked and served.

---

## Problem

A speed test runs for about 10 seconds and sends as much data as the connection can carry. The median test in this project's data sent 82 MB, and fast connections reach M-Lab's 250 MB cutoff. Most of that traffic only confirms what the first seconds already hinted at.

Stopping early is easy; stopping early **and still being right** is the hard part. In the first second, TCP is still ramping up (slow start, BBR's startup phase), so the throughput measured up to that point is a poor guide to the final number. On the test week, "throughput so far" is off by a median of **37% at 1 s**, 20% at 2 s and 14% at 3 s.

PathTrack learns the gap. From only the first *T* seconds of the server's TCP and BBR state (T = 1, 2 or 3 s), it predicts the test's final mean throughput.

## How it's used

1. **A speed test starts.** The server reports a measurement a few times a second: bytes delivered, round-trip time, congestion window, BBR's bandwidth estimate.
2. **After T seconds, the client (or the server) posts those measurements to `POST /predict`.** The request body is the same JSON the ndt7 protocol already sends, so no new instrumentation is needed. It needs the full `TCP_INFO` that M-Lab's servers send ([format](examples/README.md#format)).
3. **PathTrack replies** with the predicted final throughput, the error to expect at that T (measured on the validation week), and a decision: `stop` or `continue`.
4. **On `stop`, the client ends the test,** saving the remaining bytes and seconds. On `continue`, it asks again at the next second, and after 3 s lets the test finish.

**Who it's for:**
- **Network performance engineers** running speed tests (M-Lab clients, ISP and app speed tests): lower data cost and shorter tests.
- **Platform and SRE teams** running synthetic network probes between regions or out to the internet: cheaper, more frequent path checks.

**What it doesn't claim:** to match published research. TurboTest (NSDI 2026) solves the same problem with finer-grained data and far more training tests; see [Compared with TurboTest](#compared-with-turbotest).

## Data

**What a test is.** In an M-Lab speed test, one of M-Lab's servers sends data to the user over a single TCP connection for about 10 seconds, much like an `iperf` run. While it sends, the server snapshots the connection's kernel state: what `ss -ti` would show (bytes acknowledged, RTT, congestion window, retransmissions, BBR's bandwidth estimate). PathTrack's inputs are a test's first 1–3 seconds of snapshots; the answer it learns to predict is the final average speed.

**M-Lab NDT** (ndt7 protocol): 112,000 download tests from Oct 26–Nov 22, 2026, with 998,689 measurements from their first 3 seconds, taken from M-Lab's public BigQuery dataset (`measurement-lab.ndt.ndt7`). Licensed **CC0 1.0**; the citation is in [License and credit](#license-and-credit).

- **Filters:** download tests that ran their full length (9–15.5 s) or ended early at M-Lab's 250 MB cutoff. Tests cut short by the client are dropped, because they have no real final throughput.
- **In this repo:** the data is committed as Parquet in [`data/`](data/), so the notebook and `train.py` run without BigQuery. [`data/README.md`](data/README.md) explains the [query](sql/extract.sql), the sampling and every column.

**Known data quirks:**
- **Fewer measurements than expected, mostly on slow connections.** The server aims for one every 250 ms on average, at random gaps of 25 to 625 ms, which would be about 40 in a 10-second test. The archive has a median of 27 per full-length test: 8 for tests under 1 Mbps, and 43 for tests over 500 Mbps. The likely cause is in [M-Lab's server code](https://github.com/m-lab/ndt-server/blob/main/ndt7/download/sender/sender.go): one loop sends the data and records the measurements, so during a slow send one measurement waits and any others that come due are dropped.
- **Zeros that mean "missing"** and kernel counters that run ahead of the clock: see [docs/data-notes.md](docs/data-notes.md).

## Approach

**Features.** The measurements arrive unevenly spaced (median gap 255 ms, but one in ten is over 625 ms), so PathTrack doesn't resample them onto a grid. The GRU reads the raw sequence with the time gap as an input. The other models read summary features at T: the latest values, slopes and maxima of throughput and BBR's estimate, plus the country. Nothing after T is ever used. Details: [docs/architecture.md](docs/architecture.md).

**Models,** all compared on the same validation week:
- **baselines:** "throughput so far", and BBR's own bandwidth estimate
- **ridge regression** and **XGBoost** on the summary features, both tuned
- **neural networks (PyTorch):** an MLP on the summary features, and a GRU on the measurement sequence, each with and without dropout and an extra inner layer, tuned on learning rate, dropout rate and layer size

The served model is the one with the lowest validation error at T = 1 s: **XGBoost**. It's exported to ONNX, so the service runs ONNX Runtime and doesn't need XGBoost or PyTorch.

**Evaluation.** The target is modeled on a log scale. The headline metric is **median relative error** at each T. Splits:
- **by time:** train Oct 26–Nov 8 (50,518 tests), validate Nov 9–15, test Nov 16–22, as in deployment (learn from the past, predict the future)
- **by network:** 10% of networks (ASNs) are held out entirely, to test networks the model has never seen

Never a random split: tests from the same network and server are correlated, so a random split would leak.

## EDA highlights

From [notebook.ipynb](notebook.ipynb), section 2 (feature importance is in 3.6):

- **The target is heavy-tailed:** p10 / p50 / p90 / p99 are 5.5 / 66 / 433 / 903 Mbps. It's close to symmetric on a log scale, so the models predict `log(Mbps)`.
- **The first second is thin:** a median of 3 measurements by 1 s. 8.8% of tests have fewer than 2 and get no prediction at that point, against 1.0% at 2 s.
- **There are two kinds of test:** 15.7% are early exits at the 250 MB cutoff, with a median of 387 Mbps against 46 Mbps for full-length tests.
- **Throughput so far matters most to the model.** Shuffling it raises the median error by 27 points at T = 1 s. Next come the throughput of the latest interval (17 points) and T itself (15 points).

![Final throughput of all 112,000 tests, on a linear and a log scale](docs/images/target-distribution.png)

![XGBoost feature importance: permutation importance at T = 1 s, and share of gain](docs/images/feature-importance.png)

## Results

**Median relative error (%) at T = 1 / 2 / 3 s,** from [`web/results.json`](web/results.json). Lower is better.

| Model | Test week | Unseen networks | Unseen networks, without the largest |
|---|---|---|---|
| Baseline A: throughput so far | 36.9 / 20.0 / 13.7 | 28.5 / 14.6 / 10.0 | 30.6 / 16.5 / 11.4 |
| Baseline B: BBR's estimate | 42.4 / 38.8 / 38.2 | 33.5 / 32.3 / 32.7 | 37.5 / 34.9 / 34.9 |
| Ridge regression | 29.7 / 20.9 / 17.9 | 23.3 / 17.0 / 15.5 | 26.2 / 19.2 / 17.1 |
| MLP | 21.5 / 13.4 / 10.8 | 15.9 / 9.7 / 8.0 | 19.1 / 12.1 / 9.5 |
| GRU | 21.2 / 12.4 / 9.7 | 15.1 / 9.1 / 7.9 | 18.6 / 10.8 / 8.9 |
| **XGBoost (served)** | **21.0 / 12.8 / 10.0** | **15.3 / 9.3 / 7.3** | **18.4 / 11.3 / 8.6** |

- **Compare models within a column, not across columns.** The unseen networks are easier for every model, the baselines included. That set has 10,802 tests from 601 networks, and one network (AS7922) has 32% of them, hence the last column.
- **Tests with no prediction** aren't in these errors: 9.0% / 1.2% / 2.3% of the test week at T = 1 / 2 / 3 s. They had fewer than 2 measurements or were already over.
- **The GRU is a close second.** It's slightly better than XGBoost at 2 and 3 s on the test week. On validation it's better at 2 s, and at every T for tests under 10 Mbps. It was still improving slowly when it hit the 40-epoch limit. XGBoost is served because the choice was made on validation at T = 1 s.

### Data saved

| Test week | T = 1 s | T = 2 s | T = 3 s |
|---|---|---|---|
| Data saved by stopping every predictable test at T | 85% | 76% | 63% |
| Data already sent by T, median test (slightly low¹) | 6.0% | 16.2% | 26.5% |

¹ Counted at the last measurement before T, over the tests with a prediction at T. "Data saved" estimates the bytes at exactly T, and counts all tests: those with no prediction at T run to the end.

**The API's `stop` / `continue` decision does better than a fixed T.** A second model estimates how likely the prediction is to be within ±15% of the final speed, and says `stop` from a probability of 0.49 (chosen on validation). On the test week:

| Policy | Data saved, of all bytes | Stopped tests off by more than 15% | Data saved, average per test |
|---|---|---|---|
| **Stop when confident (0.49)** | 76.5% | 33.9% | 56.3% |
| Stop every test at 2 s | 75.9% | 45.6% | 78.1% |

It saves about the same data with fewer bad stops. **Averaged per test it saves less,** because it lets slow tests finish. It stops 14% of tests under 10 Mbps, which hold only 0.6% of all bytes, and 94–99% of tests above 100 Mbps, which hold 80%.

### Limits

- **Slow connections are the weak spot.** Under 10 Mbps, the served model is **worse than "throughput so far" at every T**: 51.7 / 33.5 / 26.3% against 44.8 / 32.7 / 25.5% on the test week.
- **The worst misses are large.** At T = 1 s, one prediction in ten is off by about 91% or more.
- **Validation errors are slightly optimistic.** Validation was used for tuning, early stopping of the training and choosing the model, so the test week is the honest number.
- **Four weeks of downloads only.** Uploads and other times of year aren't covered.

### Compared with TurboTest

TurboTest also decides test by test when to stop, and measures its error wherever it stopped, so it can't be a row in the results table. The closest comparison is data saved against error, with PathTrack's threshold lowered to 0.11 to reach about the same median error:

| | Data saved | Median error | Input | Training tests | Can stop at |
|---|---|---|---|---|---|
| TurboTest (published) | about 92% | 19% | raw TCP_INFO, 100 ms windows | about 800,000 | many points |
| PathTrack (test week) | 88.3% | 19.0% | public `ndt7` table, about 370 ms per snapshot | about 50,500 | 1, 2 or 3 s |

**This isn't like-for-like:** the inputs, training size, stopping points and test sets all differ. At this threshold, 57.5% of the tests PathTrack stops are off by more than 15%.

## Setup

You need **[uv](https://docs.astral.sh/uv/getting-started/installation/)**. It installs Python 3.12 if you don't have it, then creates the virtual environment from the locked dependencies. `make` is only a shortcut here: without it, run `uv run python -m pathtrack.checksums data` instead of `make data`.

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
uv run python train.py                   # about 2 min: trains, writes models/ and web/results.json
uv run uvicorn predict:app --port 8080   # serves the API: http://localhost:8080/docs
uv run pytest                            # about 2 min: tests
```

**The notebook doesn't need re-running:** its outputs are committed. A full run takes about 33 minutes. Section 4 (the neural networks) takes about 29 of them, and everything else about 4.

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

**The examples predict at T = 2 s, not at the headline T = 1 s,** because their last measurement comes just before 3 s. The same three tests at both:

| Example | Predicted at 1 s | Predicted at 2 s | Real final speed |
|---|---|---|---|
| `fast` | 345 Mbps | 404.5 Mbps | 422.8 Mbps |
| `slow` | 12.5 Mbps | 6.6 Mbps | 7.7 Mbps |
| `lossy` | 47.0 Mbps | 31.9 Mbps | 28.5 Mbps |

[examples/README.md](examples/README.md) says more about each test. To call the live service, replace `localhost:8080` with `https://pathtrack.jennasrunbooks.com`.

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

Or open http://localhost:8080/docs. `make docker-build docker-run` does the same build and run. The [Dockerfile](Dockerfile) installs only the runtime dependencies (no PyTorch, XGBoost or pandas), and the same image runs on Lambda.

## Deploy

The service runs as a container image on AWS Lambda in `us-east-1`, behind a Lambda Function URL, with CloudFront serving it at `https://pathtrack.jennasrunbooks.com`. The first request after a quiet period is a cold start: 2.5 s, against 0.17 s warm ([measured once each](docs/decisions.md#2026-12-24-the-api-is-live-plan-line-12)).

![The live API answering the fast example in Swagger UI](docs/images/lambda-predict.png)

**Code:** [`terraform/`](terraform/) (ECR repository, Lambda function, Function URL, CloudFront distribution and certificate, log group). **Commands**, with `.env` filled in and the state bucket created ([full steps](terraform/README.md)):

```bash
make tf-init
make tf-plan tf-apply                   # first time only: ECR repository
make ecr-push                           # builds the image, pushes it and prints its tag
make tf-plan tf-apply IMAGE_TAG=<tag>   # Lambda function and its public URL
```

## Kubernetes

The same image also runs on a local [kind](https://kind.sigs.k8s.io/) cluster, with a HorizontalPodAutoscaler (1 to 5 pods, targeting 60% CPU) and Prometheus and Grafana for monitoring. You need Docker, kind, kubectl and Helm:

```bash
make kind-up deploy-kind   # cluster, image, metrics-server, monitoring and the API
make loadtest              # 5 minutes of load, to make the autoscaler add pods
make down                  # deletes the cluster
```

**Under load, the autoscaler went from 1 to 3 pods,** and back to 1 after the load stopped. The load test sent 120 requests/s for 5 minutes ([k6 output](docs/images/loadtest-output.txt)):

- **CPU** settled near 52%, against the 60% target.
- **Requests:** 36,000, with none failed or skipped.
- **p95 latency:** 5.2 ms.

This ran on a local kind cluster on one Mac, so it shows autoscaling, not production capacity.

![Terminal output of kubectl get hpa -w: replicas rise as CPU passes the 60% target](docs/images/hpa-scale-out.png)

![Grafana during the load test: requests per second, inference latency, predicted throughput and pod count](docs/images/grafana-pathtrack.png)

**An earlier run found a bug:** ONNX Runtime's idle threads kept 5 pods near 390% CPU, with a p95 latency of 365 ms. Setting one thread per model fixed it.

**Code:** the [Helm chart](helm/charts/pathtrack) and the [load test](loadtest/job.yaml). [helm/README.md](helm/README.md) has the full steps, including how to watch the scaling and open the Grafana dashboard.

## Repository layout

```text
notebook.ipynb   train.py   predict.py   Dockerfile   Makefile
pyproject.toml   uv.lock    .python-version
sql/             BigQuery extract (M-Lab)
src/pathtrack/   shared data, feature, split and model code (used by training and serving)
data/            committed Parquet + checksums + attribution
models/          model.onnx (prediction), stop.onnx (stop decision), feature spec
examples/        bundled ndt7 measurements for /predict/example
web/             results page served at /, and results.json
terraform/       Terraform for Lambda and CloudFront
helm/            Helm chart and monitoring settings for Kubernetes (kind)
loadtest/        load test for the Kubernetes autoscaler
tests/           feature parity, ONNX parity, split leakage, API tests
docs/            architecture, decisions, data notes, images
spike/           the go/no-go check
```

More: [docs/architecture.md](docs/architecture.md) covers how the pieces fit, and [product-spec.md](product-spec.md) covers scope and plan.

## Rubric map

| Criterion | Where |
|---|---|
| Problem description | [Problem](#problem), [How it's used](#how-its-used) |
| EDA | [notebook.ipynb](notebook.ipynb) §1–2, and §3.6 for feature importance; [EDA highlights](#eda-highlights) |
| Model training | [notebook.ipynb](notebook.ipynb) §3 (ridge, XGBoost) and §4 (MLP and GRU: variation tables and tuning); [Results](#results) |
| Exporting notebook to script | [train.py](train.py) |
| Reproducibility | Committed [data](data/) + checksums, [Setup](#setup), [Run it](#run-it) |
| Model deployment | [predict.py](predict.py) (FastAPI) |
| Dependency and environment management | [pyproject.toml](pyproject.toml), [uv.lock](uv.lock), [Setup](#setup) |
| Containerization | [Dockerfile](Dockerfile), [Docker](#docker) |
| Cloud deployment | [terraform/](terraform/), [Deploy](#deploy), [live URL](https://pathtrack.jennasrunbooks.com/docs), [screenshot](docs/images/lambda-predict.png) |

## License and credit

- **Code:** [Apache-2.0](LICENSE).
- **Data:** *The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22.* https://measurementlab.net/tests/ndt. Released by Measurement Lab under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). See [ATTRIBUTION.md](data/ATTRIBUTION.md).
- **Related work:** Manda et al., *TurboTest: Learning When Less is Enough through Early Termination of Internet Speed Tests*, NSDI 2026. Cited for comparison; no code or data from it is used.
