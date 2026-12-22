# Reviewing PathTrack for ML Zoomcamp 2026

This guide is for peer reviewers of the ML Zoomcamp 2026 capstone. It maps each of the **9 rubric criteria (16 points)** to where the evidence lives and how to check it.

**You don't need** a cloud account, Google BigQuery, a GPU or Kubernetes. The data the notebook and `train.py` use is committed to the repo. Docker is only needed if you check containerization.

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

That runs a bundled real speed test through the deployed model and returns the final throughput predicted from its first 2 seconds. [examples/README.md](examples/README.md) gives the test's real final throughput, so you can check the answer. The first call after a quiet period is a Lambda cold start and takes a few seconds. If the custom domain is ever unreachable, the direct Lambda URL in the README works the same way.

## Start here (2 min)

**What it is:**
- **Input:** the measurements a speed-test server reports during the first 1–3 seconds of a test (bytes delivered, RTT, congestion window, BBR's bandwidth estimate).
- **Output:** the predicted final throughput of the full 10-second test, and the error to expect at that point.
- **Training data:** M-Lab NDT (ndt7) download tests, Oct 26–Nov 22, 2026 (CC0), about 110k tests.
- **Serving:** FastAPI + ONNX Runtime, one Docker image, deployed to AWS Lambda (live URL) and to Kubernetes on kind with autoscaling (screenshots).

## Review paths

| Path | Time | Requirements | What to do |
|---|---|---|---|
| **No-install tour** | ~10 min | Browser | Follow the numbered steps below |
| **Local** | ~20 min | [uv](https://docs.astral.sh/uv/getting-started/installation/) (installs Python 3.12 if needed) | See "Local path" below |
| **Docker** | ~10 min | Docker | See "Docker path" below |
| **Rebuild the data from BigQuery** (optional) | ~30 min | A Google account in M-Lab's Discuss group | [data/README.md](data/README.md). Not needed for grading |

**No-install tour:**

1. **Problem and results:** read [README.md](README.md), especially "Problem", "How it's used" and "Results".
2. **Notebook:** open [notebook.ipynb](notebook.ipynb) on GitHub. It's committed with outputs, so it renders without running.
3. **Live API:** open https://pathtrack.jennasrunbooks.com/docs and use **Try it out** on `POST /predict/example/{name}` (`fast`, `slow` or `lossy`), or on `POST /predict` with the contents of [examples/fast.json](examples/).
4. **Results page:** open https://pathtrack.jennasrunbooks.com/ for the results summary.
5. **Kubernetes:** the autoscaling screenshots and load-test output are in [docs/images/](docs/images/).

**Local path:**

```bash
git clone https://github.com/jennasrunbooks/pathtrack.git
cd pathtrack
uv sync --group train                    # creates .venv from uv.lock (PyTorch CPU, XGBoost, Jupyter)
make data                                # checks the committed data against SHA256SUMS
uv run jupyter lab notebook.ipynb        # optional: Restart & Run All
uv run python train.py                   # trains + exports models/model.onnx, web/results.json
uv run uvicorn predict:app --port 8080   # then open http://localhost:8080/docs
uv run pytest                            # parity, leakage and API tests
```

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
- **Evidence:** [notebook.ipynb](notebook.ipynb) section 2:
  - the target's distribution, and why it's modeled on a log scale
  - measurement cadence, and how many tests have enough measurements at each T
  - missing and zero values, and the short-test filter
  - the baselines' error at each T
  - feature importance (XGBoost gain and permutation importance)
- **Verify:** look for the target distribution, a missing-values summary, and a feature importance plot.

### 3. Model training (3)

- **Asks:** multiple models with tuned parameters. **For neural networks:** variations with and without dropout and extra inner layers, and tuning of learning rate, dropout rate and inner-layer size.
- **Evidence:** [notebook.ipynb](notebook.ipynb) sections 3–4:
  - **baselines:** throughput so far; BBR's estimate
  - **classic models:** ridge regression, XGBoost (tuned)
  - **neural networks (PyTorch):** MLP and GRU, with a table of variations: dropout on and off, with and without an extra layer, learning rate, dropout rate, layer size
- **Verify:** confirm the split is **by time** (train Oct 26–Nov 8, validate Nov 9–15, test Nov 16–22) plus a held-out set of networks, never random. Confirm results are reported per T as median relative error, and that the served model is the validation winner.

### 4. Exporting notebook to script (1)

- **Asks:** the training logic is exported to a separate script.
- **Evidence:** [train.py](train.py).
- **Verify:** `uv run python train.py` finishes and writes `models/model.onnx`, `models/feature_spec.json` and `web/results.json`.

### 5. Reproducibility (1)

- **Asks:** the notebook and the training script can be re-executed without errors, and the data is accessible.
- **Evidence:**
  - the Parquet files in [data/](data/) are committed, with `SHA256SUMS` and [ATTRIBUTION.md](data/ATTRIBUTION.md)
  - the query that produced them is [sql/extract.sql](sql/extract.sql), with instructions in [data/README.md](data/README.md)
  - random seeds are fixed
- **Verify:** run the local path. The errors `train.py` prints should match the README's "Results" table (within the small tolerance noted there).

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
  - [terraform/](terraform/) (Terraform for the Lambda function, Function URL and ECR repository)
  - README "Deploy", with the exact commands
  - live URL: https://pathtrack.jennasrunbooks.com (CloudFront in front of the Lambda Function URL)
  - screenshots in [docs/images/](docs/images/), including the Kubernetes deployment with autoscaling (module 10)
- **Verify:** run the one-command demo at the top of this file. If the URL is down when you review, the screenshots show the same calls.

## Numbers, measured not guessed

Filled in from the fresh-clone run on Jan 3 (plan line 15); they match `web/results.json`.

| What | Command | Result |
|---|---|---|
| Served model, median relative error at T = 1 / 2 / 3 s (test week) | `uv run python train.py` | _TBD_ |
| Same, on networks never seen in training (T = 1 s) | notebook §4 | _TBD_ |
| Baseline "throughput so far" at T = 1 s | notebook §2 | _TBD_ (go/no-go sample: 48%) |
| Tests | `uv run pytest` | _N passed_ |
| Lambda cold start / warm latency | `curl -w '%{time_total}'` | _TBD_ |
| Fresh clone to running API | local path above | _minutes_ |

## Known limits

- **The first second is thin.** M-Lab's archive holds about 2.3 measurements per second, unevenly spaced, so many tests have only 2–3 measurements by T = 1 s. Tests with fewer than 2 are excluded at that T, and the README reports how many.
- **Coarser than the research setup.** TurboTest used raw TCP_INFO at 100 ms windows; PathTrack uses the public `ndt7` table. Its numbers are shown for context, not as a target to match.
- **Downloads only.** Upload tests are sent by the client, so the server sees a different signal.
- **Four weeks of data.** Results are for Oct 26–Nov 22, 2026, chosen to keep Thanksgiving week out of the test set. Networks and M-Lab's servers change over time.

## How this was built

PathTrack was built by its author working with AI coding agents. The agents worked on branches and opened PRs; the author reviewed and merged every one. The process and its guardrails are in [docs/agent-team.md](docs/agent-team.md) and [docs/permissions.md](docs/permissions.md), and every PR is visible in the repo history.
