# Reviewing PathTrack for ML Zoomcamp 2026

This guide is for peer reviewers of the ML Zoomcamp 2026 capstone. It maps each of the **9 rubric criteria (16 points)** to where the evidence lives and how to check it.

**You don't need** a cloud account, Google BigQuery or a GPU. The data the notebook and `train.py` use is committed to the repo. Docker is only needed if you check containerization.

**Reviewing the submitted version.** The commit submitted on Jan 4, 2027 is tagged `capstone1-submission` and published as a [release](https://github.com/jennasrunbooks/pathtrack/releases/tag/capstone1-submission). To browse it, open [the tag](https://github.com/jennasrunbooks/pathtrack/tree/capstone1-submission). To run it:

```bash
git clone https://github.com/jennasrunbooks/pathtrack.git
cd pathtrack
git checkout capstone1-submission
```

## Try it in one command (30 s)

```bash
curl -s -X POST https://pathtrack.jennasrunbooks.com/predict/example/fast
```

That runs a bundled real speed test through the deployed model. It should answer `"predicted_mbps":404.53` and `"decision":"stop"`. The test's real final speed was **422.8 Mbps**.

- **This example predicts at T = 2 s,** not at the headline T = 1 s, because of where its measurements end. At 1 s the model gives 345 Mbps for the same test. [Both predictions for all three examples](README.md#run-it) are in the README.
- **The first call may be slow.** After a quiet period it's a Lambda cold start (2.5 s when measured, against 0.17 s warm).
- **If the custom domain is down,** call the Lambda directly:

  ```bash
  curl -s -X POST https://mlcau643bl7fhnel5x2r543iba0ymfyf.lambda-url.us-east-1.on.aws/predict/example/fast
  ```

  If that fails too, [this screenshot](docs/images/lambda-predict.png) shows the same call, and the local path below runs the same model.

## Start here (2 min)

**What it is:**
- **Input:** the measurements a speed-test server reports during the first 1–3 seconds of a test (bytes delivered, RTT, congestion window, BBR's bandwidth estimate).
- **Output:** the predicted final throughput of the full 10-second test, the error to expect at that point, and whether to stop the test now.
- **Training data:** M-Lab NDT (ndt7) download tests, Oct 26–Nov 22, 2026 (CC0). The model trains on about 50,500 tests, out of a sample of 112,000.
- **Serving:** FastAPI + ONNX Runtime, one Docker image, deployed to AWS Lambda (live URL).

## Review paths

| Path | Time | Requirements | What to do |
|---|---|---|---|
| **No-install tour** | ~5 min | Browser | Follow the numbered steps below |
| **Local** | ~20 min | [uv](https://docs.astral.sh/uv/getting-started/installation/) (installs Python 3.12 if needed) | See "Local path" below |
| **Docker** | ~10 min | Docker | See "Docker path" below |
| **Rebuild the data from BigQuery** (optional) | ~30 min | A Google account in M-Lab's Discuss group | [data/README.md](data/README.md). Not needed for grading |

**No-install tour:**

1. **Problem and results:** read [README.md](README.md), especially "Problem", "How it's used" and "Results".
2. **Notebook:** open [notebook.ipynb](notebook.ipynb) on GitHub. It's committed with outputs, so it renders without running.
3. **Live API:** open https://pathtrack.jennasrunbooks.com/docs and use **Try it out** on `POST /predict/example/{name}` (`fast`, `slow` or `lossy`), or on `POST /predict` with the contents of [examples/fast.json](examples/).
4. **Results page:** open https://pathtrack.jennasrunbooks.com/ for the results summary.

**Local path:**

```bash
git clone https://github.com/jennasrunbooks/pathtrack.git
cd pathtrack
uv sync --group train                    # creates .venv from uv.lock (PyTorch CPU, XGBoost, Jupyter)
make data                                # checks the committed data against SHA256SUMS
uv run jupyter lab notebook.ipynb        # optional: the outputs are committed
uv run python train.py                   # about 2 min; writes models/ and web/results.json
uv run pytest                            # about 2 min; parity, leakage and API tests
uv run uvicorn predict:app --port 8080   # then open http://localhost:8080/docs
```

**You don't need to re-run the notebook.** If you want to, a full run takes about 33 minutes: about 29 for section 4 (the neural networks), and about 4 for everything else.

**No `make`?** Run `uv run python -m pathtrack.checksums data` instead of `make data`.

`train.py` updates the date in `model_version`, so `git diff` will show `web/results.json` as changed.

**Calling the API from a second terminal:**

```bash
curl -s localhost:8080/healthz
curl -s -X POST localhost:8080/predict/example/fast | uv run python -m json.tool
```

**Docker path:**

```bash
docker build -t pathtrack .
docker run --rm -p 8080:8080 pathtrack
# then the same curl commands as above
```

## Criterion by criterion

Points are the rubric maximums.

### 1. Problem description (2)

- **Asks:** the problem is described, along with how the solution will be used.
- **Evidence:** [README.md](README.md) "Problem" and "How it's used"; [product-spec.md](product-spec.md) Section 1.
- **Verify:** the README says who uses it (network performance engineers running speed tests, teams running network probes), when (during a test, after 1–3 seconds), and what they get (the predicted final throughput, so the test can stop early).

### 2. EDA (2)

- **Asks:** extensive EDA: ranges, missing values, analysis of the target, and feature importance.
- **Evidence:** [notebook.ipynb](notebook.ipynb):
  - 1.2–1.3: the filters, and how many tests are left out at each T
  - 2.1: the target's distribution, and why it's modeled on a log scale
  - 2.2: ranges, missing values, and zeros that mean "missing"
  - 2.3–2.5: measurement cadence, short tests, and what limits a test
  - 2.6: the baselines' error at each T
  - 3.6: feature importance (XGBoost gain and permutation importance)
- **Verify:** look for the target distribution (2.1), the missing-values table (2.2) and the feature importance plot (3.6).

### 3. Model training (3)

- **Asks:** multiple models with tuned parameters. **For neural networks:** variations with and without dropout and extra inner layers, and tuning of learning rate, dropout rate and inner-layer size.
- **Evidence:** [notebook.ipynb](notebook.ipynb):
  - 2.6, **baselines:** throughput so far; BBR's estimate
  - 3.3–3.4, **classic models:** ridge regression and XGBoost, both tuned
  - 4.4–4.5, **neural networks (PyTorch):** MLP and GRU, each with a table of variations: dropout on and off, with and without an extra layer, learning rate, dropout rate, layer size
  - 4.6–4.7: the tuned networks over 3 seeds, all models compared, and the choice
- **Verify:** confirm the split is **by time** (train Oct 26–Nov 8, validate Nov 9–15, test Nov 16–22) plus a held-out set of networks, never random. Confirm results are reported per T as median relative error, and that the served model (XGBoost) is the validation winner at T = 1 s. The GRU is close: it's better at T = 2 s and under 10 Mbps, and was still improving slowly at its 40-epoch limit.

### 4. Exporting notebook to script (1)

- **Asks:** the training logic is exported to a separate script.
- **Evidence:** [train.py](train.py).
- **Verify:** `uv run python train.py` finishes and writes `models/model.onnx`, `models/stop.onnx`, `models/feature_spec.json` and `web/results.json`.

### 5. Reproducibility (1)

- **Asks:** the notebook and the training script can be re-executed without errors, and the data is accessible.
- **Evidence:**
  - the Parquet files in [data/](data/) are committed, with `SHA256SUMS` and [ATTRIBUTION.md](data/ATTRIBUTION.md)
  - the query that produced them is [sql/extract.sql](sql/extract.sql), with instructions in [data/README.md](data/README.md)
  - random seeds are fixed
- **Verify:** run the local path. The errors `train.py` prints should match the README's "Results" table. On another platform they may differ slightly; the tests allow 0.5 points on validation.

### 6. Model deployment (1)

- **Asks:** the model is deployed with Flask, FastAPI, BentoML or similar.
- **Evidence:** [predict.py](predict.py) (FastAPI, serving the ONNX model with ONNX Runtime).
- **Verify:** start it locally and open `/docs`, or use the live URL.

### 7. Dependency and environment management (2)

- **Asks:** a dependency file, a virtual environment, and a README explaining how to install the dependencies and activate the environment.
- **Evidence:**
  - [pyproject.toml](pyproject.toml), [uv.lock](uv.lock) (exact pinned versions) and [.python-version](.python-version)
  - dependency groups: the service needs only the runtime set; `--group train` adds PyTorch, XGBoost and Jupyter
  - README "Setup"
- **Verify:** `uv sync --group train` creates `.venv` with the locked versions. The README explains installing uv, running `uv sync`, and either activating the environment or using `uv run`.

### 8. Containerization (2)

- **Asks:** a Dockerfile, and a README describing how to build and run it.
- **Evidence:** [Dockerfile](Dockerfile); README "Docker".
- **Verify:** `docker build` and `docker run` (Docker path above), then `curl localhost:8080/healthz`.

### 9. Cloud deployment (2)

- **Asks:** code for deploying to the cloud, plus a URL for testing, or a video or screenshot of testing it.
- **Evidence:**
  - [terraform/](terraform/) (Terraform for the ECR repository, Lambda function, Function URL, CloudFront distribution and certificate)
  - README "Deploy", with the commands; every step is in [terraform/README.md](terraform/README.md)
  - live URL: https://pathtrack.jennasrunbooks.com (CloudFront in front of the Lambda Function URL)
  - a [screenshot](docs/images/lambda-predict.png) of the live API answering a request
  - **also on Kubernetes,** on a local kind cluster rather than in the cloud: a [Helm chart](helm/charts/pathtrack) with a HorizontalPodAutoscaler, Prometheus and Grafana, and a [load test](loadtest/loadtest.js); README "Kubernetes". Evidence from a load test: the [autoscaler adding pods](docs/images/hpa-scale-out.png), the [Grafana dashboard](docs/images/grafana-pathtrack.png) and the [k6 output](docs/images/loadtest-output.txt)
- **Verify:** run the one-command demo at the top of this file. The fallbacks are listed there too. Running the Kubernetes setup is optional; the steps are in [helm/README.md](helm/README.md).

## Numbers, measured not guessed

Errors are median relative errors at T = 1 / 2 / 3 s, from `web/results.json`.

| What | Where to check | Result |
|---|---|---|
| Served model, test week | `uv run python train.py` | **21.0% / 12.8% / 10.0%** |
| Baseline "throughput so far", test week | same, or notebook 2.6 | 36.9% / 20.0% / 13.7% |
| Served model, networks never seen in training | `uv run python train.py` | 15.3% / 9.3% / 7.3% (without the largest network: 18.4% / 11.3% / 8.6%) |
| Baseline, networks never seen in training | same, or notebook 2.6 | 28.5% / 14.6% / 10.0% (30.6% / 16.5% / 11.4%) |
| Stopping when the API says `stop`, test week | `uv run python train.py` | saves 76.5% of bytes; 33.9% of stopped tests are off by more than 15% |
| Tests | `uv run pytest` | 206 passed |
| Lambda cold start / warm latency | `curl -w '%{time_total}'` | 2.5 s / 0.17 s ([measured once each](docs/decisions.md#2026-12-24-the-api-is-live-plan-line-12)) |
| Kubernetes load test: 120 requests/s for 5 min, on a local kind cluster on one Mac | [k6 output](docs/images/loadtest-output.txt), [HPA screenshot](docs/images/hpa-scale-out.png) | 1 → 3 pods, then back to 1; CPU near 52% (target 60%); 36,000 requests, none failed or skipped; p95 5.2 ms |

The unseen networks are easier for the baseline too, so compare the two within the same set.

## Known limits

- **Worse than the baseline on slow connections.** Under 10 Mbps, "throughput so far" beats the served model at every T on the test week: 44.8% / 32.7% / 25.5% against 51.7% / 33.5% / 26.3%.
- **The first second is thin.** M-Lab's archive holds about 2.7 measurements per second, unevenly spaced, so a test has a median of 3 by T = 1 s. Tests with fewer than 2 get no prediction: at 1 s that's 9.0% of the test week.
- **Validation errors are slightly optimistic.** Validation was used for tuning and early stopping, so the test week is the honest number.
- **Coarser than the research setup.** TurboTest used raw TCP_INFO in 100 ms windows; PathTrack uses the public `ndt7` table. Its numbers are shown for context, not as a target to match.
- **Downloads only.** Upload tests are sent by the client, so the server sees a different signal.
- **Four weeks of data.** Results are for Oct 26–Nov 22, 2026, chosen to keep Thanksgiving week out of the test set. Networks and M-Lab's servers change over time.

## How this was built

PathTrack was built by its author working with AI coding agents. The agents worked on branches and opened PRs; the author reviewed and merged every one. The process and its guardrails are in [docs/agent-team.md](docs/agent-team.md) and [docs/permissions.md](docs/permissions.md), and every PR is visible in the repo history.
