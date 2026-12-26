# PathTrack: product specification

**Status:** GO (decided Fri Dec 11, 2026, after the feasibility check in Section 3.5). Building the graded capstone version.
**Course:** DataTalksClub ML Zoomcamp 2026, **Capstone 1**. Capstone 2 is the fallback.
**Due:** **Mon Jan 4, 2027, 23:00 UTC**. Peer reviews (3) due Mon Jan 11. Fallback: Capstone 2, due Mon Jan 18, 23:00 UTC.
**Repo:** `jennasrunbooks/pathtrack` (created Dec 12) · **License:** Apache-2.0 for code. M-Lab data is CC0 1.0 (see [Data](#3-data)).
**Edited by:** Jenna and the planner only. Implementers propose changes in their PR description (see [Section 13](#13-working-rules-for-coding-agents)).

---

## 1. Summary

**One-liner:** *PathTrack watches the first second of an internet speed test and predicts its final throughput, letting the test stop early and save most of the bytes it would have sent.*

**Problem.** A speed test runs for about 10 seconds and moves as much data as the path allows: hundreds of megabytes on a fast connection, millions of times a day across M-Lab alone. Most of that traffic only confirms what the first second already suggested. But throughput in the first second is still ramping up (TCP slow start, BBR's startup phase), and the throughput measured up to that point badly underestimates the final number: on the validation week, its median error is 37% at 1 s (40% on full-length tests).

**Solution.**
1. **Data:** M-Lab's public ndt7 speed tests in BigQuery. Each test carries the server's TCP and BBR state, sampled about 2.7 times a second.
2. **Prediction:** from only the first *T* seconds of that state (T = 1, 2 or 3 s), predict the test's final mean throughput. Compare simple baselines, tuned XGBoost and a PyTorch neural network over the snapshot sequence.
3. **Serving:** the model is exported to ONNX and served by one FastAPI service, deployed to AWS Lambda as the public test URL, and to Kubernetes (kind, with HPA) as the platform demo.

**Users:**
- **Network performance engineers** running speed tests (M-Lab clients, ISP and app speed tests): stop tests early to cut data cost and test time.
- **Platform and SRE teams** running synthetic network probes between regions or to the internet: cheaper, more frequent path checks.

### Goals (graded capstone version)

- **Throughput regression at T = 1, 2, 3 s,** on the log of final `MeanThroughputMbps`, reported as median relative error against two no-ML baselines.
- **A neural network trained the way the capstone rubric asks:** variations with and without dropout and an extra inner layer, plus tuning of learning rate, dropout rate and inner-layer size (Section 5.2).
- **Honest evaluation:** split by time, with a second held-out set of networks (ASNs) the model never saw. Never a random split (Section 5.3).
- **One ONNX artifact, two serving targets:** Lambda (test URL) and kind with HPA (module 10).
- **Every rubric criterion met for 16/16** (Section 9), with a light review path for peers (`REVIEWING.md`).

### Non-goals (for the graded version)

- **No live probe.** The ndt7 probe CronJob that stops real tests early is Could-tier, after submission (Section 12).
- **No EKS, KServe or SageMaker** before submission. All Could-tier.
- **No upload tests.** Download only. Uploads have a different sender (the client), so the server-side signal differs.
- **No claim to match TurboTest.** It uses raw TCP_INFO at 100 ms windows and 800k training tests. We use the public `ndt7` table at about 370 ms per snapshot. We compare against it, and say why the numbers differ.

---

## 2. Course rules that constrain the build

- **Deliverables at the repo root:**
  - `README.md` (problem + how to run)
  - data, committed or with clear download instructions
  - `notebook.ipynb` (prep, EDA, feature importance, model selection and tuning)
  - `train.py` (trains the final model and saves it)
  - `predict.py` (loads the model and serves it as a web service)
  - dependency files
  - `Dockerfile`
  - a deployment URL, or a video or screenshot of the deployed service in use
- **Scope:** capstones are expected to cover all modules, including neural networks (8), serverless (9) and Kubernetes (10). KServe (11) is optional.
  - **We train neural networks no matter what.** The MLP and GRU, with the rubric's variations and tuning (Section 5.2), are Must-tier even if XGBoost turns out better.
  - **Training and serving are separate decisions.** The served model is whichever wins on validation (Section 5.2). If that's XGBoost, the README says so, and the NN results still sit in the comparison table as evidence for module 8.
- **Plagiarism (0 points):** no re-use of the ML Zoomcamp midterm (FaultTrack) or of other courses' projects, in full or in part. PathTrack shares no data, task, model or application code with FaultTrack or ConsoleTrack. Infrastructure **patterns** (Terraform modules, Helm charts, observability stack, Makefile and CI conventions, devcontainer) are re-used, adapted rather than pasted. AWS resource names use the `pt-` prefix.
- **Peer review:** Jenna reviews 3 projects by Jan 11. Skipping fails the submission.
- **AI assistance:** not forbidden, but the project is graded as Jenna's work. She reviews every PR and must be able to explain every line (see `docs/agent-team.md`).

### Lessons carried over from the FaultTrack midterm

- **A lighter review path.** `REVIEWING.md` leads with a one-call demo (`curl` against the Lambda URL) and a 5-minute path. The README stays short; depth goes in `docs/`.
- **Declare every dependency, and read pinned data.** Training and notebook run from committed Parquet with checksums, never from a live query.
- **Pin the artifact to the reported numbers with tests,** with a small tolerance, and say which platform the numbers come from.
- **Check whether a zero means "missing"** before filling it (Section 3.4 lists the known cases).
- **Group the splits to match the data's structure, and say why** (Section 5.3).

---

## 3. Data

### 3.1 Source, license and citation

- **Dataset:** M-Lab NDT, ndt7 protocol, download tests. BigQuery view `measurement-lab.ndt.ndt7` (one of 15 views in `measurement-lab:ndt`; confirmed Dec 11).
- **License:** CC0 1.0 Universal ("No Rights Reserved"). Redistribution of derived files is allowed.
- **Citation (README and `data/ATTRIBUTION.md`):** *The M-Lab NDT Data Set, <date range used>. https://measurementlab.net/tests/ndt*, plus M-Lab's BibTeX entry.
- **Related work, cited not copied:** TurboTest (Manda et al., NSDI 2026), which predicts final throughput from partial ndt7 tests and decides when to stop. Its code and data aren't released.

### 3.2 Access and cost

- **Access:** Jenna's Google account is in M-Lab Discuss, which allows queries in the `measurement-lab` project. M-Lab pays for them. Confirmed Dec 11 (`bq ls`, schema check, dry run and the 1k-test pull all worked).
- **Cost to us: $0.** Jenna's account has no GCP billing account. Every query is run by `make extract`, which:
  - passes `--project_id=measurement-lab` explicitly,
  - dry-runs first and stops over a byte limit,
  - sets `--maximum_bytes_billed` as a hard cap,
  - writes results to local files, never to a BigQuery table.
- **Size:** the extract reads about **9.7 GB per day** (8.1–11.2 GB; less on weekends) and **271.9 GB for all 28 days** (run Dec 14). The go/no-go spike read 39.8 GB per day, most likely because it took `ARRAY_LENGTH` of the whole measurement array (not verified); the extract names only the fields it needs. M-Lab's per-user daily limit is far above this, so it isn't a constraint.
- **Who runs queries:** **Jenna only, from the Mac host.** Agents have no Google credentials. Everything downstream of the extract runs on committed files.

### 3.3 What we use

One row per download test, from `measurement-lab.ndt.ndt7` (field paths checked against the schema on Dec 11):

| Field | Use | Units / notes |
|---|---|---|
| `id` | test key | |
| `date` | partition filter, time split | |
| `a.MeanThroughputMbps` | **target** (log scale) | Mbps. Computed by M-Lab's ETL as `8 × BytesAcked / ElapsedTime` from the **last** server measurement |
| `a.MinRTT`, `a.LossRate` | EDA only (they're end-of-test values, so they'd leak) | ms; `BytesRetrans / BytesSent` |
| `client.Network.ASNumber` | ASN hold-out split; not a feature (Section 4) | |
| `client.Geo.CountryCode` | feature (top countries + `other`) | |
| `raw.Download.ServerMeasurements[]` | the snapshot sequence | about 2.7 per second, unevenly spaced |
| ↳ `TCPInfo.ElapsedTime` | snapshot time | **µs** since test start |
| ↳ `TCPInfo.BytesAcked` | throughput so far | bytes |
| ↳ `TCPInfo.RTT`, `RTTVar`, `MinRTT` | path delay | **µs** (unlike `a.MinRTT`, which is ms) |
| ↳ `TCPInfo.SndCwnd`, `CAState` | congestion state | packets; enum |
| ↳ `TCPInfo.TotalRetrans`, `BytesRetrans` | loss | cumulative |
| ↳ `TCPInfo.RWndLimited`, `SndBufLimited`, `BusyTime` | who's limiting the test: the client's receive window, the server's send buffer, or the network | cumulative µs |
| ↳ `TCPInfo.DeliveryRate` | kernel's delivery-rate estimate | bytes/s |
| ↳ `BBRInfo.BW`, `BBRInfo.MinRTT` | BBR's bandwidth and RTT estimates | **bytes/s** (not bits); µs |
| final `BytesAcked`, final `ElapsedTime` | the test-length filter (Section 3.4) | |

**Not used:** `measurement-lab.ndt.tcpinfo`. M-Lab's ETL keeps only every 10th snapshot there (`thinSnaps` in `m-lab/etl`, still in place as of Oct 2026), and the `ndt7` view already holds the series a client sees during a test.

### 3.4 Known quirks and filters (handled in `sql/extract.sql` and `src/pathtrack/data.py`)

Figures are from the full extract (Oct 26–Nov 22, 112,000 tests, checked Dec 14). Where the Dec 11 sample of 1,000 tests from 2025-06-01 (Section 3.5) differed, its figure is given in brackets.

- **Fewer snapshots than the spec suggests.** The server aims for one every 250 ms on average (25–625 ms), but the archive holds a median of **27 per full-length test**, about 2.7 per second (sample: 17, 2.32 per second). Median gap 255 ms, p90 625 ms (sample: 299 and 651 ms). Slow tests have the fewest: a median of 8 under 1 Mbps, against 43 over 500 Mbps. The likely cause is that the server sends data and records snapshots in one loop, so snapshots that come due during a slow send are dropped (docs/decisions.md, Dec 25). **Consequence:** features use the raw, unevenly spaced snapshots with Δt as an input, not a fixed resampling grid.
- **Thin first second.** Median 3 snapshots at or before 1 s; 66% of tests have 3 or more (sample: 55%). Tests with fewer than 2 snapshots at or before T are excluded **at that T only**: 8.8%, 1.0% and 0.5% at T = 1, 2, 3 s. The share excluded is reported for each T.
- **Tests already over at T** (final `ElapsedTime` ≤ T) are also excluded at that T, since there's nothing left to predict, and counted separately: 26, 209 and 2,149 tests at T = 1, 2, 3 s, all fast early exits.
- **Short tests.** In the sample, 42.5% of tests were short: median 4.5 s, 15 Mbps, 7.5 MB, and only 50 of 425 were the 250 MB early exit.
  - **Keep:** full-length tests (final `ElapsedTime` 9–15.5 s) and early exits (final `BytesAcked` ≥ 240 MB). In the extract: 94,399 full-length tests (median 46 Mbps) and 17,601 shorter early exits (median 387 Mbps).
  - **Drop:** other short tests. They were cut off by the client or user, so they have no real "final" throughput.
- **Zero or missing target (1.4% of the sample):** dropped. A 0 here means "missing", not a measured zero.
- **Units differ between fields** (µs vs ms, bytes/s vs bits/s). `data.py` converts everything to Mbps and ms in one place.
- **`MinRTT` sentinel (found Dec 14 in the EDA):** 31 early snapshots (all before 0.63 s) have `MinRTT` and `BBRInfo.MinRTT` = 4,294,967,295 µs (2³² − 1, "no RTT sample yet"), with `RTT` = 0. `data.py` sets both to 0, which means "missing" as it does for BBR's bandwidth (decided Dec 15). With `min_rtt` = 0, `rtt_ratio` is 1.
- **Limited time above elapsed time:** `RWndLimited` exceeds `ElapsedTime` in 187 snapshots, so `features.py` clips `rwnd_limited_frac` and `sndbuf_limited_frac` to 1. `BusyTime` runs ahead of `ElapsedTime` in 98% of snapshots (it seems to count from connection setup); it isn't a feature.
- **Heavy-tailed target:** p10 / p50 / p90 / p99 = 5.5 / 66 / 433 / 904 Mbps (sample: 1.1 / 23.8 / 208 / 766). The extract is faster than the sample. The filters drop the slow short tests and keep the fast early exits, but that isn't the whole story: full-length tests alone have a median of 46 Mbps. Model `log(Mbps)`.

### 3.5 Evidence from the feasibility check (Dec 11)

`spike/feasibility.sql` → `spike/feasibility.sh` → `spike/feasibility_check.py`, on 1,000 download tests from 2025-06-01:

| Check | Result |
|---|---|
| Bytes scanned, one day | 39.8 GB |
| Snapshots per test (median) | 17 |
| Gap between snapshots | median 299 ms, p10 78, p90 651 |
| Tests with ≥ 3 snapshots before 1 s | 55% |
| Full-length tests (9–15.5 s) | 57% |
| BBR `BW`, ASN, country present | 100%, 100%, 100% |
| **Baseline "throughput so far", median relative error** | **T = 1 s: 48% · 2 s: 25% · 3 s: 16%** (575 full-length tests) |
| Short tests that were early exits | 50 of 425 |

**Findings that go into the README:**
1. **The first second is where the problem is.** The no-ML baseline is already down to 16% median error by 3 s, which leaves little to gain there. The headline result is T = 1 s, and T = 2 s is the trade-off point.
2. **The public table is coarser than the research setup:** about 2.3 snapshots per second, not 10 windows per second.
3. **Most short tests aren't early exits**, and the filter has to tell them apart.

### 3.6 Extract, sample and data in the repo

- **Window (decided Dec 11, moved a week earlier Dec 12):** 28 days, **Oct 26–Nov 22, 2026**.
  - train Oct 26–Nov 8 · validation Nov 9–15 · test Nov 16–22
  - Moved to keep Thanksgiving week (Nov 23–29, Thanksgiving on Nov 26) out of the test set: US home, travel and mobile traffic shifts that week, so it wouldn't represent an ordinary week.
  - The newest week is the test set, as in deployment: train on the past, predict the future.
- **Sampling:** a deterministic hash sample per day, `ORDER BY FARM_FINGERPRINT(id) LIMIT 4000` after the filters, so each day keeps exactly 4,000 tests (about 110k in total). Sampling doesn't lower bytes scanned; the column list and date filter do.
- **Only the first 3 s of snapshots** are kept, plus the final `BytesAcked` and `ElapsedTime` for the filter.
- **Files:**
  - `data/raw/` (gitignored): the per-day JSON from BigQuery.
  - `data/pathtrack_tests.parquet` and `data/pathtrack_snapshots.parquet` (**committed**, one row per test and one row per snapshot), with `data/SHA256SUMS` and `data/ATTRIBUTION.md`. Expected size is tens of MB. If it's over 50 MB, attach it to a GitHub release instead and `make data` downloads and verifies it.
  - `data/README.md`: the query, the window, the filters, row counts per split, checksums.
- **Reviewers never need BigQuery.** `make data` verifies the committed files (`python -m pathtrack.checksums data`, standard library only, so it runs after a plain `uv sync`); `make extract` (Jenna only) rebuilds them.

---

## 4. Features

**Shared code:** `src/pathtrack/features.py` is imported by the notebook, `train.py`, `predict.py` and the Lambda. It uses **NumPy only**, because the service image has no pandas (Section 8); loading and filtering with pandas live in `data.py`. A parity test checks that a fixture test's features from the API equal the training row.

**Cutting at T.** For each test and each T in {1, 2, 3} s, keep the snapshots with `ElapsedTime ≤ T`. Nothing after T is ever used. A test can appear at all three T values, always in the same split.

**"(log)" in the tables below** means `log1p` (log of 1 + the value), so a zero, such as no bytes acknowledged yet or no BBR estimate yet, stays finite. The target (Section 5.1) uses plain `log`, since it's always > 0.

**Per-snapshot sequence (for the GRU):**

| Feature | Definition |
|---|---|
| `t` | snapshot time, s |
| `dt` | time since the previous snapshot, s (0 for the first) |
| `tput_cum` | `8 × BytesAcked / ElapsedTime`, Mbps (log) |
| `tput_inst` | Mbps over the last interval, from the change in `BytesAcked` / `dt` (log) |
| `bbr_bw` | `8 × BBRInfo.BW`, Mbps (log) |
| `delivery_rate` | `8 × DeliveryRate`, Mbps (log) |
| `rtt`, `rttvar`, `min_rtt` | ms |
| `rtt_ratio` | `RTT / MinRTT` (queueing) |
| `cwnd` | packets (log) |
| `retrans_rate` | `BytesRetrans / BytesAcked` so far |
| `rwnd_limited_frac`, `sndbuf_limited_frac` | cumulative limited time / `ElapsedTime` |
| `ca_state` | one-hot (Open, Disorder, CWR, Recovery, Loss) |

Numeric features are standardized with statistics from the **training split only**, stored in `models/feature_spec.json`.

**Aggregated features at T (for the baselines, linear model, XGBoost and MLP):**
- the last value of every sequence feature
- max and slope (least squares over the window) of `tput_inst` and `bbr_bw`
- `n_snapshots`; `dt_mean`, the mean gap between consecutive snapshots, (last `t` − first `t`) / (`n_snapshots` − 1)
- `T`
- `country` (top 30 by training count, the rest `other`)

**ASN is not a feature.** It has tens of thousands of values, it would let the model memorize networks, and it would make the ASN hold-out set meaningless. It's used only to build that set.

---

## 5. Modelling and evaluation

### 5.1 Target and metrics

- **Target:** `y = log(MeanThroughputMbps)`. Predictions are converted back with `exp`.
- **Headline metric:** **median relative error** (MdRE), `median(|ŷ − y| / y)` in Mbps, per T.
- **Also reported:**
  - p90 relative error, and the share of tests within ±15%
  - MAE on the log scale (what the models optimize)
  - error by throughput bucket (< 10, 10–100, 100–500, > 500 Mbps) and by country (top 10)
  - the share of tests excluded at each T (too few snapshots)

### 5.2 Models

All models are compared on the same validation split, and tuned on it. Trained models are scored on the test split and the ASN hold-out once, for the final table. Baselines A and B have nothing to fit or tune, so the EDA reports them on every set.

| Model | Role | What to tune |
|---|---|---|
| Baseline A: "throughput so far" (`tput_cum` at T) | the no-ML floor | none |
| Baseline B: BBR's bandwidth estimate at T | the kernel's own guess | none |
| Ridge regression | linear model | `alpha` |
| XGBoost | gradient boosting; the strong tabular model | `learning_rate`, `max_depth`, `min_child_weight`, `n_estimators` (early stopping on validation) |
| **MLP** (PyTorch) on aggregated features | NN on the same inputs as XGBoost | see below |
| **GRU** (PyTorch) on the snapshot sequence | NN on the raw sequence; variable length, packed sequences | see below |

**Neural-network variations (rubric wording, module 8):**

| Variation | Values |
|---|---|
| Dropout | none vs. 0.2 / 0.5 |
| Extra inner layer | without vs. with one more dense layer before the output |
| Inner-layer size | GRU hidden 32 / 64 / 128; dense 32 / 64 |
| Learning rate | 1e-4 / 1e-3 / 1e-2 (Adam) |

- **Training:** Huber loss on `y`, early stopping on validation MdRE, best checkpoint saved.
- **Fixed seeds,** and the spread over 3 seeds reported for the final NN.
- **Experiment tracking (Should):** MLflow, local file store under `mlruns/` (gitignored), every variation logged.

**The final model** (decided Dec 11) is whichever has the lowest validation MdRE at T = 1 s, with T = 2 s as a tie-break, whether or not it's a neural network. It's exported to ONNX either way:
- **GRU or MLP:** `torch.onnx.export`, with a dynamic sequence-length axis for the GRU.
- **XGBoost:** `onnxmltools` with the XGBoost converter.

A parity test checks that the ONNX output matches the original model to 1e-4 on a fixed batch.

**Early-stop head (Should).** A classifier on the same inputs predicts "the regression error at T is within ±15%". The API turns it into `stop` or `continue` (Section 6). Evaluated as the share of bytes saved against the share of tests that stopped with an error over 15%, compared with stopping at a fixed T. This is also the one like-for-like comparison with TurboTest (Section 5.4).

### 5.3 Splits

- **Time split:** train Oct 26–Nov 8, validation Nov 9–15, test Nov 16–22.
- **ASN hold-out:** before splitting by time, 10% of ASNs (chosen by a hash of the ASN) are set aside **entirely**. They're reported separately, as "networks the model has never seen". One large ISP can dominate a set, so the README reports how many tests and ASNs the hold-out holds, and its largest ASN's share. On the full extract that's AS7922 with 32% of the hold-out's tests, so hold-out results are reported **with and without the largest ASN** (decided Dec 15; the split itself is unchanged).
- **Never random.** Tests from the same network and server are correlated, so a random split leaks. Implemented once, in `src/pathtrack/evaluation.py`.

### 5.4 Results table (README "Results")

MdRE at T = 1 / 2 / 3 s for every model, on the test split and the ASN hold-out (with and without its largest ASN), with:
- the bytes a T-second test sends as a share of the full test (from the data)

**Compared with TurboTest** (a separate paragraph in README "Results", not a row in the table above). TurboTest decides per test when to stop, and reports its error wherever it stopped, so its headline can't sit next to a fixed-T column. The fair comparison is **bytes saved against error**:
- their headline (about 92% of bytes saved at 19% median relative error, ε = 15) next to the early-stop head's bytes saved and error at the same tolerance
- the setup differences: raw TCP_INFO at 100 ms windows vs. the public `ndt7` table at about 370 ms; about 800k vs. about 50,500 training tests (of 112,000 in the whole sample); adaptive stopping vs. fixed T
- if the early-stop head is cut, the paragraph gives their numbers and the differences, and says plainly there's no like-for-like figure

---

## 6. Serving

**One FastAPI app (`predict.py`), one container image,** used by Docker, Lambda and Kubernetes. The model runs in **ONNX Runtime**; PyTorch and XGBoost aren't in the service image.

- **`POST /predict`:** takes the ndt7 server measurements a client received so far (the same JSON shape ndt7 sends: `TCPInfo` and `BBRInfo` blocks with `ElapsedTime`). Builds features with the shared code and returns:

  ```json
  {
    "predicted_mbps": 87.4,
    "T_s": 1.0,
    "elapsed_s": 1.4,
    "decision": "stop",
    "confidence": 0.91,
    "expected_error": {"median_rel": 0.21, "source": "validation, T=1s"},
    "bytes_saved_est": 94371840,
    "model_version": "2026.12.24-xgb-a41c09"
  }
  ```

  **Which T a request uses (decided Dec 17):** the largest T in {1, 2, 3} s at or before the latest measurement's `ElapsedTime`; measurements after T are ignored. `T_s` is that cut, and `elapsed_s` is the latest measurement's time. The request is rejected with a 422 and a clear message if the latest measurement is under 1 s, or if fewer than 2 snapshots fall at or before T. These are the training exclusions (Section 3.4), so the API never predicts outside what the model was scored on.

  **Optional `country`** (decided Dec 22): a two-letter code next to `measurements`, because ndt7 messages don't carry it and the model uses it. Without it, the model input is `country_other`, which costs 0.1–0.4 points of validation MdRE.

  **Early-stop decision** (served since Dec 22): `confidence` is the classifier's probability that the prediction is within ±15% of the final speed, and `decision` is `"stop"` from 0.49 up, else `"continue"`. `bytes_saved_est` is a rough, low-side estimate for `"stop"`, else `null`. The API keeps no state: a client asks at 1, 2 and 3 s and stops at the first `"stop"`.

  `expected_error` comes from `web/results.json`, written by `train.py`, never hardcoded; it's the served model's validation error at the request's T. `model_version` is the training date, the model name and the first 6 characters of `models/model.onnx`'s SHA-256 (decided Dec 21): a commit hash from a branch disappears in a squash merge, but the file hash can always be checked.
- **`POST /predict/example/{name}`:** runs a bundled example test (fast, slow, lossy), so reviewers can try it with one `curl` and no payload.
- **`GET /`:** static results page (`web/index.html`), which reads its numbers from `/results.json`.
- **`GET /results.json`:** every offline result, as `train.py` wrote it (`web/results.json`).
- **`GET /healthz`**, **`GET /docs`** (Swagger UI), **`GET /metrics`** (Prometheus: prediction count, inference latency histogram, predicted Mbps histogram).

**Deployment targets:**

| Target | Tier | How | Evidence for reviewers |
|---|---|---|---|
| **AWS Lambda** | **Must** (cloud deployment, module 9) | Same image with the AWS Lambda Web Adapter extension, in ECR. **Function URL** (no API Gateway), auth `NONE`, reserved concurrency 5 by default (`RESERVED_CONCURRENCY`; -1 only in an account whose own limit is 10, because AWS then rejects a reservation), 512 MB, `arm64` architecture by default (`LAMBDA_ARCH`; `x86_64` is the fallback if ONNX Runtime fails on arm64 Lambda), 7-day log retention. Terraform in `terraform/`, names prefixed `pt-` | Live URL in README + `REVIEWING.md`; screenshot |
| **kind + HPA** | **Should** (module 10) | Plain Helm, three pinned releases installed by `make deploy-kind`: **metrics-server** (kind doesn't ship it, and the HPA needs it; `--kubelet-insecure-tls` on kind), **kube-prometheus-stack** (values in `helm/values/monitoring.yaml`), and the chart `helm/charts/pathtrack` (Deployment, Service, HPA, probes, requests and limits); load test with k6 showing the HPA scale out | Screenshots + the load-test output in `docs/images/` |
| Local Docker | Must (containerization) | `make docker-build docker-run` | README "Docker" |

- **AWS account and Terraform state (decided Dec 13):** everything lives in a dedicated `pathtrack` spoke account in Jenna's AWS Organization, used through an AWS CLI profile of the same name. Terraform state is in S3 in that account: bucket `pt-tfstate-<suffix>` (a global name, so no region in it), key `pathtrack/terraform.tfstate`, S3-native locking (`use_lockfile = true`, no DynamoDB table). The bucket is created once by `scripts/bootstrap-state.sh` (`make bootstrap`): versioned, SSE-S3, public access blocked, bucket-owner-enforced, TLS-only policy; it never prints the account ID. Settings come from a gitignored `.env`, with `.env.example` committed: `NAME_SUFFIX` is required, and the profile (`pathtrack`), region (`us-east-1`), `RESERVED_CONCURRENCY` and `LAMBDA_ARCH` have defaults. `make tf-init` passes the bucket and region as `-backend-config`, and `make tf-plan` / `make tf-apply` pass the rest as `TF_VAR_*`, so there's no `backend.hcl` or `tfvars` file. These four targets are host-only.
- **Cost guardrails:** the concurrency cap above; Jenna's AWS Organization budget, which covers this account (no PathTrack budget, decided Dec 24); all resources tagged `project=pathtrack`. The Lambda stays up through peer review (Jan 11, or Jan 25 for Capstone 2).
- **Region:** `us-east-1` (decided Dec 12). CloudFront only accepts ACM certificates from `us-east-1`, so keeping the Lambda there too means one region and one provider. Regional names follow the `pt-<component>-use1-<suffix>` pattern.
- **Custom domain (Should, plan line 12):** `https://pathtrack.jennasrunbooks.com`.
  - ACM certificate in `us-east-1`, validated with a CNAME Jenna adds at Namecheap.
  - CloudFront distribution with the Function URL as origin, all HTTP methods allowed; caching off for `/predict*`, `/healthz`, `/docs` and `/metrics`, on for the static page at `/`.
  - Namecheap CNAME `pathtrack` → the distribution's `*.cloudfront.net` name.
  - Cost: about $0 (free public certificate; traffic within CloudFront's monthly free allowance).
  - **The raw Function URL stays the Must-tier test URL and the fallback.** It doesn't depend on certificate validation or DNS propagation.
  - **Accepted gap:** the Function URL keeps auth `NONE`, so it's also reachable without CloudFront. Restricting it to CloudFront (Origin Access Control + IAM auth) would require a signed payload hash on every `POST /predict`, which breaks the plain `curl` demo. The concurrency cap limits the compute cost, not data transfer; recorded in `docs/permissions.md`.

---

## 7. Architecture and repo layout

**Data and model flow.** Reviewers start at the committed Parquet; the dashed part needs M-Lab access.

```mermaid
flowchart LR
    BQ[("BigQuery<br/>measurement-lab.ndt.ndt7<br/>CC0")] -.->|make extract<br/>Jenna only| R["data/raw/<br/>per-day JSON<br/>(gitignored)"]
    R -.-> P["data/*.parquet<br/>+ SHA256SUMS<br/>(committed)"]
    P --> N["notebook.ipynb<br/>EDA, baselines, XGBoost, NN variations"]
    P --> T["train.py"]
    T --> M["models/model.onnx<br/>feature_spec.json<br/>web/results.json"]
    M --> API["predict.py<br/>FastAPI + ONNX Runtime"]
    API --> IMG["one container image"]
    IMG --> L["AWS Lambda (us-east-1)<br/>Function URL"]
    CF["CloudFront<br/>pathtrack.jennasrunbooks.com"] --> L
    IMG --> K["kind: Deployment + HPA<br/>+ Prometheus/Grafana"]
```

**Request flow.** `/predict` uses the same `src/pathtrack/features.py` as training.

```mermaid
flowchart LR
    C["Client<br/>(reviewer, curl, /docs)"] -->|"POST /predict<br/>ndt7 measurements so far"| A["predict.py"]
    A --> FE["src/pathtrack/features.py"]
    FE --> O["model.onnx<br/>(ONNX Runtime)"]
    O -->|"predicted Mbps<br/>+ expected error (+ decision)"| C
```

```
pathtrack/                  # repo root (jennasrunbooks/pathtrack)
├── README.md               # problem, data + citation, EDA highlights, results, how to run, rubric map
├── REVIEWING.md            # peer-review guide: one-call demo first, then the 5-minute path
├── AGENTS.md               # coding-agent rules + commands; points here
├── product-spec.md         # this file (Jenna + planner only)
├── LICENSE                 # Apache-2.0 (code)
├── notebook.ipynb          # course deliverable (root); the only notebook
├── train.py                # course deliverable (root)
├── predict.py              # course deliverable (root): FastAPI app
├── Makefile                # extract, data, train, serve, test, lint, typecheck, docker-build, docker-run, ecr-push, bootstrap, tf-init, tf-plan, tf-apply, tf-check, helm-lint, kind-up, deploy-kind, loadtest, down
├── pyproject.toml, uv.lock, .python-version
├── sql/extract.sql         # BigQuery extract (run in measurement-lab, via make extract)
├── data/
│   ├── README.md           # query, window, filters, row counts, checksums
│   ├── raw/                # gitignored
│   ├── pathtrack_tests.parquet
│   ├── pathtrack_snapshots.parquet
│   ├── SHA256SUMS
│   └── ATTRIBUTION.md      # M-Lab citation, CC0
├── src/pathtrack/          # package (src layout), installed by uv sync
│   ├── __init__.py
│   ├── data.py             # load Parquet, unit conversions, filters
│   ├── features.py         # shared: cut at T, sequence tensors (GRU), aggregated features (XGB, MLP)
│   ├── evaluation.py       # the only split + metric code: time split, ASN hold-out, MdRE by T
│   ├── models.py           # baselines, GRU, MLP definitions
│   └── extract.py          # make extract: dry run, byte cap, per-day pull (Jenna only)
├── models/                 # model.onnx, feature_spec.json (committed; small)
├── web/                    # static results page + results.json
├── examples/               # bundled ndt7 measurement JSON for /predict/example/{name}
├── tests/                  # feature parity, ONNX parity, API smoke, split leakage, metric pinning
├── terraform/              # Terraform (us-east-1): pt- ECR repo, Lambda, Function URL, CloudFront + ACM, log group (Jenna applies)
├── helm/
│   ├── values/             # monitoring.yaml (kube-prometheus-stack on kind)
│   └── charts/pathtrack/   # Helm chart
├── loadtest/               # k6 script + Kubernetes Job
├── docs/
│   ├── images/             # README figures + deployment screenshots
│   ├── architecture.md
│   ├── permissions.md      # controls per actor + accepted gaps
│   ├── agent-team.md       # roles, issue → PR flow, parallel-agent rules, access
│   ├── decisions.md        # go/no-go record + later decisions, dated
│   └── proposed-workflows/ # agent-proposed .github/ files; a human moves them
├── scripts/bootstrap-state.sh  # creates the S3 state bucket (make bootstrap; Jenna, host only)
├── .env.example            # names of the host settings; the real .env is gitignored
├── spike/                  # go/no-go: feasibility.sql, feasibility.sh, feasibility_check.py, sample_1k.json
├── .claude/                # human-owned: guardrails, hooks, qa-reviewer agent
├── .devcontainer/          # dev environment
├── .github/
│   ├── workflows/ci.yaml   # path-aware lint, tests, image build, terraform validate
│   └── dependabot.yaml
└── Dockerfile              # service image (FastAPI + ONNX Runtime + Lambda Web Adapter)
```

---

## 8. Development environment

**Python work happens in the devcontainer** (Linux, Python 3.12, uv). On the Mac host only: `make extract` (Google credentials), image builds, `terraform apply`, kind and Helm, and the submission tag.

| Task | Command (devcontainer, repo root) |
|---|---|
| Install / sync | `uv sync` (add `--group train` for training work) |
| Add a dependency | `uv add <pkg>` (service) · `uv add --group train <pkg>` · `uv add --dev <pkg>` |
| Verify data | `make data` |
| Train + export | `uv run python train.py` (writes `models/` and `web/results.json`) |
| Serve locally | `uv run uvicorn predict:app --port 8080` |
| Lint / types / tests | `make lint` · `make typecheck` · `make test` (runs with `--group train`; tests import pyarrow) |

**Dependency groups** keep the service image small enough for Lambda:

| Group | Contents |
|---|---|
| runtime | fastapi, uvicorn, pydantic, numpy, onnxruntime, prometheus-client |
| `train` | pandas, pyarrow, scikit-learn, xgboost, torch (CPU wheels via a `[tool.uv.sources]` index), onnx, onnxmltools, mlflow. XGBoost's Linux-only NCCL dependency (GPU collectives, about 200 MB) is dropped with a `[tool.uv] override-dependencies` entry, since training is CPU only; `xgboost-cpu` isn't used because it has no macOS wheels |
| `dev` | jupyter, ipykernel, matplotlib, ruff, basedpyright, pytest, httpx |

**Rules** (same as FaultTrack):
- Never run `uv` on the Mac against the repo's `.venv`; it holds Linux binaries. Mac runs use `UV_PROJECT_ENVIRONMENT=.venv-mac`.
- `src/` layout with hatchling, so `uv sync` installs `pathtrack` as an editable package.
- `[tool.ruff]` (line length 88; rules E4, E7, E9, F, I, B, UP) and `[tool.pyright]` in `pyproject.toml`; `spike/` excluded from both.

---

## 9. Grading rubric (16 points) and how we meet it

| Criterion | Max | Full marks means | Where in this repo | Done |
|---|---|---|---|---|
| Problem description | 2 | README explains the problem and how the solution is used | `README.md`: Problem, Users, How it's used | ☐ |
| EDA | 2 | Ranges, missing values, target analysis, feature importance | `notebook.ipynb` §2: target distribution (log), snapshot cadence, test-length filter, missing values, per-T baseline error, XGBoost gain + permutation importance | ☐ |
| Model training | 3 | Multiple models + tuning; **for NNs:** with and without dropout and extra inner layers, tuning of learning rate, dropout rate and inner-layer size | `notebook.ipynb` §3–4: baselines, ridge, XGBoost, MLP, GRU; variation table (Section 5.2) | ☐ |
| Export to script | 1 | `train.py` | `train.py` | ☐ |
| Reproducibility | 1 | Notebook and script run; data accessible | committed Parquet + `SHA256SUMS`; `make data`; fresh-clone check (line 15) | ☐ |
| Deployment | 1 | Served by a web service | `predict.py` (FastAPI) | ☐ |
| Dependencies and environment | 2 | Dependency file + venv; README on install and run | `pyproject.toml` + `uv.lock`; README "Setup" | ☐ |
| Containerization | 2 | Dockerfile + README on build and run | `Dockerfile`; README "Docker" | ☐ |
| Cloud deployment | 2 | Deployment code + test URL, or video/screenshot | `terraform/` (Terraform) + `pathtrack.jennasrunbooks.com` (Function URL as fallback); screenshots; kind + HPA in `helm/` (module 10) | ☐ |

---

## 10. Plan to Mon Jan 4, 2027

**`ws-<n>`** is the plan line number in the `#` column. It's used in branch names (`ws-5-features`) and issue titles (`ws-5: shared library`).

**Cadence:** daily, with the usual 1 day off per week (2 at most). No holiday break (decided Dec 11). **Tiers:** **M** = Must (all 16 points), **S** = Should, **C** = Could (Section 12, after submission).

| # | Tier | Workstream | Deliverables | Target | Status |
|---|---|---|---|---|---|
| 1 | M | Go/no-go | M-Lab access; schema check; 1k-test pull; checks; decision logged | Fri Dec 11 | Done (Dec 11) |
| 2 | M | Repo access | `jennasrunbooks/pathtrack` created; `jksprattler-agent` fine-grained PAT scoped to it; `dev-agent` env updated | Sat Dec 12 | Done (Dec 12) |
| 3 | M | Scaffold | `product-spec.md`, `README.md` and `REVIEWING.md` drafts (_TBD_ sections filled by later lines), `AGENTS.md`, `docs/agent-team.md`, `docs/decisions.md`, `LICENSE`, `.gitignore`, `.devcontainer/`, `pyproject.toml` (groups, `[build-system]`, ruff, pyright), `src/pathtrack/__init__.py`, `uv.lock`, `Makefile` skeleton; `spike/` moved in; **PR CI** (path-aware, `ci-ok`), branch protection, Dependabot (uv, github-actions, docker, terraform); labels + milestone | Sun Dec 13 | Done (Dec 13) |
| 4 | M | Extract | `sql/extract.sql` (filters from Section 3.4, first 3 s only, final bytes and time); `src/pathtrack/extract.py` + `make extract` with dry run and byte cap; `make data` (verifies `SHA256SUMS`); Jenna runs the extract; Parquet + `SHA256SUMS` + `ATTRIBUTION.md` + `data/README.md` committed | Tue Dec 15 | Done (Dec 14) |
| 5 | M | Shared library | `data.py`, `features.py` (cut at T, sequence + aggregate), `evaluation.py` (time split, ASN hold-out, metrics); split-leakage test; feature parity fixture | Wed Dec 16 | Done (Dec 14) |
| 6 | M | Notebook: EDA | Section 9 EDA list; baselines A and B by T | Fri Dec 18 | Done (Dec 17) |
| 7 | M | Notebook: classic models | Ridge, XGBoost tuned; results by T; feature importance. **Gate:** XGBoost beats baseline A at T = 1 s | Sun Dec 20 | Done (Dec 17) |
| 8 | M (+S) | Notebook: neural networks | MLP + GRU, the variation table, tuning, checkpoints, 3 seeds for the final NN; **S:** MLflow, early-stop head | Wed Dec 23 | Done (Dec 17; S items Dec 21) |
| 9 | M | `train.py` + ONNX | Trains the chosen model; ONNX export + parity test; `models/`, `web/results.json`; metric-pinning test | Thu Dec 24 | Done (Dec 21) |
| 10 | M | `predict.py` + tests | `/predict`, `/predict/example/{name}`, `/`, `/healthz`, `/metrics`; Pydantic models; API smoke tests; `examples/` | Fri Dec 25 | Done (Dec 22) |
| 11 | M | Container | `Dockerfile` (uv, no `train` group, Lambda Web Adapter); CI image build; `make docker-build docker-run`; local test on the Mac | Fri Dec 25 | Done (Dec 22) |
| 12 | M (+S) | **Lambda deploy** | Terraform in `terraform/` (`us-east-1`; `pt-` ECR, Lambda, Function URL, logs); Jenna applies; live Function URL; screenshot. **Hard gate:** working by Sat Dec 26. **S:** ACM certificate + CloudFront + Namecheap CNAMEs for `pathtrack.jennasrunbooks.com` | Sat Dec 26 | Done (Dec 24) |
| 13 | S | Kubernetes | Helm chart + HPA + probes + resources on kind; metrics-server; kube-prometheus-stack and a Grafana panel; `make deploy-kind` (plain Helm, pinned versions); load test showing scale-out; screenshots. **Cut** if not working by Mon Dec 28 | Mon Dec 28 | Done (Dec 25) |
| 14 | M | README + review path | README (problem, data + citation, EDA, results table, how to run, rubric map); `REVIEWING.md` (one-call demo first); `web/index.html`; `docs/architecture.md` | Fri Jan 1 | Done (Dec 24) |
| 15 | M | Reproducibility check | Fresh clone in a new devcontainer: `make data` → notebook → `train.py` → `predict.py` → Docker → live URL; fix what breaks | Sun Jan 3 | Done (Dec 25) |
| 16 | M | **Submit** | On `main`: `git tag -a capstone1-submission -m "ML Zoomcamp 2026 capstone 1 submission"`, push, publish a release; submit the repo URL and the tagged commit's ID in the course form | **Mon Jan 4, before 23:00 UTC** | ☐ |
| 17 | M | Peer reviews | 3 reviews (Jenna) | Mon Jan 11 | ☐ |

**If line 7's gate or line 12's gate slips by more than 2 days,** switch the target to Capstone 2 (Jan 18), keep the same order of work, and say so in `docs/decisions.md`.

**Buffer order (what to cut first):** the early-stop head (line 8 S), then MLflow, then line 13. Never cut lines 6–9, 12, 14 or 15.

**PR CI (`ci.yaml`)** follows FaultTrack's design: a `changes` job writes one output per job from `git diff --name-only`; jobs are skipped with `if:` rather than a top-level `paths:` filter; `ci-ok` is the only required check and also fails on the `do-not-merge` label; the `full-ci` label and pushes to `main` run everything.

| Job | Runs when the PR touches | Does |
|---|---|---|
| `lint` | `**/*.py`, `*.ipynb`, `pyproject.toml`, `uv.lock` | `uv lock --check` (with `UV_FROZEN` unset, or it only validates), `make lint`, `make typecheck` |
| `test` | `src/**`, `tests/**`, `train.py`, `predict.py`, `pyproject.toml`, `uv.lock`, `data/**`, `models/**`, `examples/**` | `uv sync --frozen --group train`, `pytest` |
| `docker` | `Dockerfile`, `.dockerignore`, `src/**`, `predict.py`, `pyproject.toml`, `uv.lock`, `models/**`, `web/**`, `examples/**` | `docker build` (no push) |
| `terraform` | `terraform/**` | `terraform fmt -check`, `terraform validate`, `tflint` with the AWS ruleset from `terraform/.tflint.hcl` (no plan, no credentials) |
| `helm` | `helm/**` | `helm lint`, `helm template` |
| `ci-ok` | always | passes if every job passed or was skipped |

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| Schedule (Jan 4, 23:00 UTC; holidays) | Tiered plan; gates on Dec 20 and Dec 26; Capstone 2 as fallback |
| Modules 8–10 are new ground (PyTorch, ONNX, Lambda, kind + HPA) | NN work starts Dec 21 with the MLP (simplest); ONNX parity test early (line 9); Lambda gate Dec 26 |
| The NN doesn't beat XGBoost | Acceptable if both are tuned. Report it; serve whichever wins (both export to ONNX) |
| Sparse first second (median 3 snapshots) | Report the share excluded per T; raw-sequence GRU with Δt; T = 2 s as the trade-off point |
| Leakage (correlated tests, end-of-test fields) | Time split + ASN hold-out in one module, with a test; `a.MinRTT` and `a.LossRate` never used as features |
| BigQuery cost | `make extract` only, with dry run, byte cap and `measurement-lab` billing; no billing account on Jenna's side |
| A reviewer can't reproduce | Committed Parquet + checksums; pinned `uv.lock`; fresh-clone check |
| Training/serving skew | One `features.py`; feature parity and ONNX parity tests |
| Lambda image too large or slow to start | ONNX Runtime only, no torch or xgboost in the image; 512 MB memory; measure cold start and report it (Dec 24: 2.5 s for the first request after idle, 0.17 s warm) |
| AWS cost | Function URL (no API Gateway); concurrency cap; AWS Organization budget; kind runs locally |
| Plagiarism rules | Project code written for this repo; patterns re-used, not code; M-Lab and TurboTest credited |

---

## 12. Could-tier and stretch (after submission)

- **ShellCheck for `scripts/`** (decided Dec 13): add `scripts/**` to CI with a ShellCheck step, so maintainer scripts like `bootstrap-state.sh` get checked. Not plan work before submission.
- **Longer GRU training** (decided Dec 17): the tuned GRU was still improving at the 40-epoch limit (best epochs 38, 34, 38) and trailed XGBoost by 0.3 points at T = 1 s on validation, while beating it at T = 2 s and under 10 Mbps. Re-run it with a higher limit, and compare on the test split.
- **ndt7 probe CronJob** (on kind or EKS): runs real ndt7 downloads rarely, stops early on the model's decision, and records predicted vs. actual throughput and bytes saved. Respect M-Lab's fair-use guidance.
- **EKS** deployment of the Helm chart (record, then destroy the same day).
- **KServe** InferenceService for the ONNX model; canary between two models.
- **Three-way serving comparison:** Lambda vs. FastAPI on Kubernetes vs. KServe (p50/p99 latency, cold start, cost per 1,000 predictions).
- **SageMaker** training job or serverless endpoint (also AWS MLA exam practice). Decided Dec 11: after submission, or before it only if every Must and Should line is done with time to spare.
- **Monitoring with ground truth:** every completed test reports its real throughput, so drift and error alerts can use real labels.
- **Scheduled refresh:** a CronJob that pulls last week's tests for evaluation; retraining stays manual.
- **Suite integration:** degraded-path alerts labeled for FaultTrack and ConsoleTrack.

---

## 13. Working rules for coding agents

These also go into `AGENTS.md`.

- **Read this spec before starting any workstream.** Implement only what the current plan line (Section 10) needs. No Could-tier work before line 16.
- **This spec is edited only by Jenna and the planner.** Propose changes in the PR description.
- **Branches:** `ws-<n>-<short-name>`, PRs against `main`. Jenna merges. Never move or delete the `capstone1-submission` tag.
- **Code:** written fresh for this repo; don't copy code from other projects, students or courses. Deliverables stay at the root. Any change to `features.py` keeps the parity tests green.
- **Data:**
  - **No queries.** Agents have no Google credentials and never run `make extract` or `bq`. If a task needs new data, say so in the PR and stop.
  - Only the committed Parquet, `SHA256SUMS` and `spike/sample_1k.json` are data in git. Never commit `data/raw/` or credentials.
- **Evaluation:** use `src/pathtrack/evaluation.py` only. Never a random split. Never use end-of-test fields (`a.*`, anything after T) as inputs. Report MdRE per T, on the test split and the ASN hold-out.
- **Environment:** Python only via `uv run …` in the devcontainer. Dependencies only via `uv add` / `uv remove`, committing `pyproject.toml` and `uv.lock` together. Keep torch, xgboost and mlflow out of the runtime group.
- **Before opening a PR:** `make lint`, `make typecheck` and `make test` pass. CI runs the same checks.
- **No infrastructure actions.** No `terraform apply`, no AWS or kind access, no image pushes. Agents write Terraform, Helm and Dockerfiles; Jenna applies them from the host.
- **Workflow files:** the agent's token has no `Workflows` permission. Proposed `.github/` files go in `docs/proposed-workflows/`.
- **Report blocks; don't work around them.**

---

## 14. Open questions

Answered Dec 11–12 and recorded in `docs/decisions.md`: data window (Oct 26–Nov 22), region (`us-east-1`), custom domain (Should), served model (validation winner), SageMaker (Could-tier), name (PathTrack).

1. **Snapshot gaps:** why does the archive hold about 27 measurements per full-length test (sample: 17) instead of about 40? Doesn't block the build; worth a question on M-Lab Discuss for the README.
