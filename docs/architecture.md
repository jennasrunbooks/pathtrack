# Architecture

How data becomes a served prediction, as built. The plan is in [product-spec.md](../product-spec.md).

## Pipeline

```mermaid
flowchart LR
    BQ[("BigQuery<br/>measurement-lab.ndt.ndt7<br/>CC0")] -.->|"make extract<br/>maintainer only"| R["data/raw/<br/>per-day JSON<br/>(gitignored)"]
    R -.-> P["data/*.parquet<br/>+ SHA256SUMS<br/>(committed)"]
    P --> N["notebook.ipynb<br/>EDA, tuning, model choice"]
    P --> T["train.py"]
    N -->|"chosen settings,<br/>copied by hand"| T
    T --> M["models/<br/>model.onnx, stop.onnx,<br/>feature_spec.json"]
    T --> W["web/results.json"]
    M --> API["predict.py<br/>FastAPI + ONNX Runtime"]
    W --> API
    API --> IMG["one container image"]
    IMG --> L["AWS Lambda (us-east-1)<br/>Function URL"]
    CF["CloudFront<br/>pathtrack.jennasrunbooks.com"] --> L
```

Only the maintainer runs the dashed steps, which need M-Lab access. Everyone else starts at the committed Parquet.

**A full rebuild, in order:**

1. `make extract` (maintainer only) rebuilds `data/` from BigQuery. Skip it to use the committed data.
2. `make data` checks `data/` against `SHA256SUMS`.
3. `notebook.ipynb` compares the models and picks the settings. `train.py` has the chosen settings written in, so it doesn't need the notebook to have run.
4. `make train` writes `models/` and `web/results.json`. If the data or features changed, `make train-all` also retrains the models that aren't served.
5. `make test` checks that the artifacts agree with each other and with the data.
6. The maintainer builds the image and deploys it: [`terraform/README.md`](../terraform/README.md).

## Module boundaries

All shared code lives in `src/pathtrack/`, installed as an editable package by `uv sync`.

| Module | Owns | Doesn't do |
|---|---|---|
| `data.py` | loading Parquet, unit conversion (to s, ms, Mbps), filters, the ndt7 JSON loader, per-T exclusions (`features_table` calls `features.features_at` and counts tests already over or with too few snapshots) | feature formulas, splits, metrics |
| `features.py` | the only feature code: cut at T, snapshot sequences (GRU), aggregates (XGBoost, MLP). NumPy only, so serving can import it | pandas, model code |
| `evaluation.py` | the only split and metric code: time split, ASN hold-out, date folds for cross-fitting, median relative error by T, early-stop metrics | random splits |
| `models.py` | baselines, MLP and GRU definitions | training loops for serving |
| `extract.py` | `make extract`: dry run, byte cap, per-day pull | runs in CI or in the devcontainer |
| `checksums.py` | `make data`: writes and verifies `data/SHA256SUMS`. Standard library only, so it runs without the `train` group | reads Parquet contents |

### Public functions

Units are the canonical ones from `data.py`: seconds, ms, Mbps, bytes, packets. A **`Snapshots`** is one test's server measurements as a `dict[str, np.ndarray]` with the keys in `features.SNAPSHOT_FIELDS` (`t_s`, `bytes_acked`, `rtt_ms`, `rttvar_ms`, `min_rtt_ms`, `cwnd`, `total_retrans`, `bytes_retrans`, `ca_state`, `rwnd_limited_s`, `sndbuf_limited_s`, `busy_s`, `delivery_rate_mbps`, `bbr_bw_mbps`, `bbr_min_rtt_ms`), sorted by `t_s`.

**`pathtrack.data`** (pandas, imported inside the functions that use it, so `import pathtrack.data` works in the service image)

| Function | Input | Output |
|---|---|---|
| `load_tests(data_dir=None, check=True)` | `data/pathtrack_tests.parquet` | DataFrame, one row per test: `id`, `date` (`datetime.date`), `mean_throughput_mbps` (target, Mbps), `asn` (`Int64`, nullable), `country`, `final_elapsed_s` (s) and `final_bytes_acked` (bytes), the last two for filters only. Raises `DataError` if a row breaks spec §3.4 |
| `load_snapshots(data_dir=None, check=True)` | `data/pathtrack_snapshots.parquet` (µs, bytes/s) | DataFrame: `id` + `SNAPSHOT_FIELDS` in canonical units, sorted by `id`, `t_s` |
| `check_tests(tests)`, `check_snapshots(snaps, tests=None)` | DataFrames above | nothing, or `DataError` naming every broken filter |
| `snapshots_by_test(snaps)` | snapshot DataFrame | `dict[id, Snapshots]` |
| `convert_raw(raw)` | dict of raw columns in M-Lab units (µs, bytes/s) | `Snapshots`. The one unit conversion, used by both loaders. Sets the `MinRTT` sentinel (2³² − 1 µs, "no RTT sample yet") to 0 |
| `snapshots_from_ndt7(measurements)` | list of ndt7 server measurements (`TCPInfo`, `BBRInfo` blocks; µs, bytes/s) | `Snapshots`, identical to the Parquet path (parity test) |
| `ended_by(tests, T)` | tests DataFrame, T in s | bool array: the test was over at T (final time ≤ T), so it's excluded at T |
| `features_table(tests, snaps_by_id, T)` | tests of one split, `dict[id, Snapshots]`, T in s | `FeatureTable`: kept `ids`, `rows` (`Features`), `countries`, `y_mbps`, and the counts `n_total`, `n_test_over`, `n_too_few` (`.exclusions` for `report_by_t`) |
| `bytes_sent(table, tests, snaps_by_id)` | a `FeatureTable`, its split's tests, snapshots | `(bytes acknowledged at the last snapshot ≤ T, final bytes)` per kept test. For reporting only |
| `bytes_at_exactly_t(table, tests, snaps_by_id)` | as `bytes_sent` | estimated bytes acknowledged at exactly T per kept test: a straight line to the next snapshot, or to the end of the test where there is none. Reads past T, so for reporting only |
| `countries_of(tests)` | tests DataFrame | one country code (or `None`) per test, for `fit_feature_spec` |

**`pathtrack.features`** (NumPy and the standard library only; a test checks the imports)

| Function / name | Input | Output |
|---|---|---|
| `T_VALUES`, `MIN_SNAPSHOTS` | | `(1.0, 2.0, 3.0)` s; 2 |
| `SEQUENCE_FEATURE_NAMES` | | 19 per-snapshot columns: `t`, `dt` (s), `tput_cum`, `tput_inst`, `bbr_bw`, `delivery_rate` (log1p Mbps), `rtt`, `rttvar`, `min_rtt` (ms), `rtt_ratio` (1 where `min_rtt` is 0), `cwnd` (log1p packets), `retrans_rate`, `rwnd_limited_frac`, `sndbuf_limited_frac` (both clipped to [0, 1]), `ca_open` … `ca_loss` (one-hot) |
| `AGGREGATE_NUMERIC_NAMES` | | 26 columns: `last_<each sequence feature>`, `tput_inst_max`, `tput_inst_slope`, `bbr_bw_max`, `bbr_bw_slope` (log1p Mbps, per s for slopes), `n_snapshots`, `dt_mean` (s), `T` (s) |
| `cut_at(snapshots, T)` | `Snapshots`, T in s | `Snapshots` with `t_s ≤ T` only |
| `sequence_features(snapshots)` | cut `Snapshots` | float64 `(n, 19)` |
| `aggregate_features(sequence, T)` | `(n ≥ 2, 19)` array | float64 `(26,)` |
| `features_at(snapshots, T)` | `Snapshots` (cut inside), T in s | `Features(T, sequence, aggregate)` or `Excluded(T, "too_few_snapshots", n)` when fewer than 2 snapshots are at or before T |
| `fit_feature_spec(rows, train_countries, row_ids)` | training-split `Features` at every T; one country per training test; the test id of each row | JSON-ready dict for `models/feature_spec.json`: feature names, means and stds (one-hot columns 0 and 1), top-30 `countries`. Aggregate statistics pool every row; sequence statistics pool each test's longest kept cut once, so fast tests already over by 3 s still count |
| `encode(features, country, spec)` | `Features`, country code or `None`, the spec | `(sequence, aggregate)`, standardized. `aggregate` ends with the country one-hot (top 30, then `other`) |

**`pathtrack.models`** (torch; imported by the notebook and `train.py`, never by `predict.py`)

| Function / name | Input | Output |
|---|---|---|
| `baseline_a(aggregates)`, `baseline_b(aggregates)` | raw (not standardized) `Features.aggregate` rows, `(n, 26)` | Mbps, `(n,)`: throughput so far, and BBR's bandwidth estimate. B falls back to A where BBR has no estimate yet |
| `NNConfig` | | one network variation (spec §5.2): `kind` (`"mlp"` or `"gru"`), `size` (dense width or GRU hidden size), `extra_layer`, `dropout`, `lr` (Adam), `huber_delta`, plus `batch_size`, `max_epochs`, `patience` |
| `MLP`, `GRUNet` | encoded aggregates `(batch, n_agg)`; or padded sequences `(batch, len, 19)` + lengths + static inputs (`T`, country one-hot) | `log(Mbps)`, `(batch,)`. The GRU runs a packed sequence, so padding never reaches it |
| `NNData`, `pad_sequences(seqs)` | encoded rows of one set | aligned float32 arrays: `y`, `agg`, zero-padded `seq` + `lengths`, `static` |
| `fit(cfg, train, val, val_key, seed, checkpoint)` | config, two `NNData`, a function from validation `log(Mbps)` predictions to a key (lower is better) | `FitResult`: the network with its best epoch's weights, per-epoch history, time taken. Adam + Huber loss, seeded weights and batch order, early stopping on `val_key`; saves the best weights to `checkpoint` if given |
| `predict(model, data)` | trained network, `NNData` | `log(Mbps)` per row, float64 |

**`pathtrack.evaluation`** (pandas for the splits; metrics take arrays)

| Function | Input | Output |
|---|---|---|
| `asn_bucket(asn)`, `is_holdout_asn(asn)` | ASN (int) or missing | SHA-256 of the decimal string (`"none"` if missing) mod 100; held out if < 10 |
| `asn_holdout(tests)` | tests DataFrame with `asn` | `(kept, held_out)` |
| `holdout_summary(held_out)` | hold-out DataFrame | `HoldoutSummary`: tests, ASNs, null-ASN tests, largest ASN and its share |
| `time_split(tests)` | tests DataFrame with `date` | `{"train", "validation", "test"}`: Oct 26–Nov 8, Nov 9–15, Nov 16–22. Raises if a date is outside the window |
| `split(tests)` | tests DataFrame | the three time splits plus `asn_holdout` (removed first) and `asn_holdout_ex_largest` (a subset of the hold-out) |
| `without_largest_asn(held_out)` | hold-out DataFrame | the hold-out without its largest ASN's tests (spec §5.3, decision of Dec 15); null-ASN tests kept |
| `metrics(y_true_mbps, y_pred_mbps)` | arrays in Mbps (> 0) | `Metrics`: `n`, `mdre`, `p90_re`, `within_15` (fractions), `mae_log` |
| `report_by_t(per_t)` | `{T: (y_true_mbps, y_pred_mbps, ExclusionCounts)}` | one dict per T: the metrics plus `n_test_over`, `n_too_few` and their shares |
| `date_folds(dates, n_folds)` | one `datetime.date` per row | fold number per row, for cross-fitting on train: blocks of consecutive dates, so a date never spans two folds |
| `early_stop_metrics(p_within, rel_err, bytes_at_t, final_bytes, threshold)` | `(n_tests, n_T)` arrays, NaN where excluded at T; bytes per full test | `EarlyStopMetrics` for stopping at the first T with `p_within >= threshold`: share stopped, bytes saved (pooled and mean per test), share of stopped tests with error > 15%, median relative error |
| `throughput_buckets(y_true_mbps)` | final Mbps | each test's `THROUGHPUT_BUCKETS` label: `<10`, `10-100`, `100-500`, `>500` |
| `report_by_group(y_true_mbps, y_pred_mbps, group_of, groups)` | arrays in Mbps, each test's group, the groups to report | one dict per group with tests: `group` plus the metrics |
| `bytes_share(bytes_at_t, final_bytes)` | bytes per test | `median_share` (median of each test's share) and `share_of_total` (all bytes by T / all final bytes) |

## Artifacts

| Artifact | Written by | Read by |
|---|---|---|
| `data/*.parquet`, `data/SHA256SUMS` | `make extract` (maintainer) | notebook, `train.py`, tests |
| `models/model.onnx` | `train.py` | `predict.py` |
| `models/stop.onnx` | `train.py` | `predict.py` (`confidence`, `decision`) |
| `models/feature_spec.json` | `train.py` | `predict.py` (feature order, standardization statistics) |
| `web/results.json` | `train.py` | `predict.py` (`expected_error`, `model_version`), `web/index.html` |

`train.py` (`make train`, about a minute and a half on CPU) writes the four model artifacts together, and nothing if a step fails. `make train-all` (`--all-models`, about 8 minutes) also trains and scores ridge, the MLP and the GRU for the results table. A default run keeps the scores those models already have, and stops with an error if the feature spec or either baseline's scores have changed since. `tests/test_train.py` retrains the model and the early-stop classifier, and checks that the committed files agree with each other.

**`models/model.onnx`**: the served XGBoost, one `TreeEnsembleRegressor` node.

- input `x`: float32 `(batch, 57)`, the `aggregate` vector from `features.encode`
- output `log_mbps`: float32 `(batch, 1)`, natural log of the predicted Mbps

**`models/stop.onnx`**: the early-stop classifier (spec §5.2), one `TreeEnsembleClassifier` node. It takes the same `x` as `model.onnx`.

- output `probabilities`: float32 `(batch, 2)`; column 1 is the probability that the served model's error at T is within ±15%
- output `label`: the class at a 0.5 cut, which nothing uses

**`models/feature_spec.json`**: the dict from `fit_feature_spec`, fitted on the training split. Its keys:

| Key | Content |
|---|---|
| `version`, `T_values`, `min_snapshots` | spec version; the cuts, s; fewest snapshots a row needs |
| `sequence_features`, `sequence_mean`, `sequence_std` | 19 names in order, with their standardization statistics |
| `aggregate_features`, `aggregate_mean`, `aggregate_std` | the 57 model inputs in order (26 aggregates, 30 countries, `country_other`), with their statistics |
| `countries` | top 30 country codes by training tests |
| `n_train_rows`, `n_train_tests` | training rows (one per test and T) and distinct tests |

**`web/results.json`**: every score `train.py` measured. Errors are stored as fractions (0.21 = 21%). Its keys:

| Key | Content |
|---|---|
| `model_version` | `<UTC training date>-xgb-<hash>`: the first 6 characters of the SHA-256 of `models/model.onnx`. A test recomputes it from the committed file |
| `expected_error` | keyed by T (`"1"`, `"2"`, `"3"`): `{"median_rel", "source"}`, the served model's validation MdRE. `predict.py` picks the entry for the request's T |
| `model` | name, hyperparameters, `n_trees` kept by early stopping, `n_train_rows` |
| `other_models` | `ridge`, `mlp`, `gru`: their settings, and the networks' best epoch |
| `trained_on` | platform, Python and XGBoost versions of the last run, for the served model |
| `asn_holdout` | `HoldoutSummary`: tests, ASNs, the largest ASN and its share |
| `sets` | `validation`, `test`, `asn_holdout`, `asn_holdout_ex_largest` → `served`, `baseline_a`, `baseline_b`, `ridge`, `mlp`, `gru` → the rows of `evaluation.report_by_t`, one per T |
| `test_breakdowns` | test split only: `by_throughput_mbps` and `by_country` (the 10 countries with the most test-split tests) → `served`, `baseline_a` → one row per T and `group` |
| `bytes_sent` | per set, one row per T: `median_share` and `share_of_total` of the full test's bytes, over the `n` tests kept at T |
| `early_stop.model` | the classifier's name, hyperparameters, `n_trees` and `crossfit_folds` (blocks of training dates used for its labels) |
| `early_stop.sets` | the same four sets → `head_0.49`, `head_0.11` (stop at the first T where the probability reaches the threshold), `fixed_1s`, `fixed_2s`, `fixed_3s` (every test stopped at T) → `evaluation.early_stop_metrics`. `bytes_saved` and `bytes_saved_mean` count bytes at the last snapshot; the same keys ending in `_at_t` estimate them at exactly T |
| `early_stop.test_by_throughput_mbps` | test split only, at `threshold` 0.49: `groups` has the same metrics per throughput bucket, plus `share_of_bytes`, the bucket's part of all the full tests' bytes. `over_15` and `mdre_stopped` are `null` if no test in a bucket stops |

## Serving

One FastAPI app (`predict.py`) runs the regressor and the early-stop classifier in ONNX Runtime. It loads both sessions once at startup, and a missing file stops startup. It listens on `$PORT` (default 8080). Endpoints: `POST /predict`, `POST /predict/example/{name}`, `GET /`, `/results.json`, `/healthz`, `/metrics`, `/docs`.

**Results page:** `GET /` serves `web/index.html`, one static file with no build step and no external scripts. In the browser it reads `GET /results.json` (the file `train.py` wrote) for every number it shows, and its example buttons call `POST /predict/example/{name}`.

```mermaid
flowchart LR
    C["Client<br/>(reviewer, curl, /docs)"] -->|"POST /predict<br/>ndt7 measurements so far"| D["data.py<br/>convert units"]
    D --> F["features.py<br/>cut at T, encode"]
    F --> O["model.onnx<br/>predicted Mbps"]
    F --> S["stop.onnx<br/>chance it's within ±15%"]
    O --> R["predict.py<br/>response"]
    S --> R
    R -->|"predicted Mbps, expected error,<br/>stop or continue"| C
```

`data.py` and `features.py` are the same code training uses.

**Request** (`POST /predict`): `{"measurements": [...], "country": "US"}`.

- `measurements`: ndt7 messages in any order. Messages without `TCPInfo` are skipped, and a missing `BBRInfo` counts as 0. All 13 `TCPInfo` fields the model reads are required, as non-negative integers in M-Lab's units.
- `country`: optional two-letter code. ndt7 messages don't carry it; without it the model input is `country_other`.

**From request to prediction:** `data.snapshots_from_ndt7` → T is the largest of 1, 2 and 3 s at or before the latest measurement → `features.features_at` → `features.encode` with `models/feature_spec.json` → ONNX Runtime → `exp`. The same input row goes through `models/stop.onnx` for the early-stop decision. A test checks that this input equals `train.design`'s row for the same test. Startup fails if either model's input width and the feature spec disagree.

**Response:** `predicted_mbps`, `T_s` (the cut used), `elapsed_s` (latest measurement), `expected_error` (validation error at `T_s`), `model_version`, and the early-stop fields:

- `confidence`: the classifier's probability that the prediction is within ±15% of the final speed, not rounded.
- `decision`: `"stop"` if `confidence` is at least 0.49 (`predict.STOP_THRESHOLD`), else `"continue"`. At T = 3 s, `"continue"` means let the test finish.
- `bytes_saved_est`: for `"stop"` only, else `null`. The bytes a 10 s test at `predicted_mbps` would send, capped at 250 MB, minus the latest `BytesAcked` (which can be after T), never below 0. A rough, low-side estimate: see [decisions.md](decisions.md), Dec 22.

**422** for a malformed body, a latest measurement under 1 s, or fewer than 2 measurements at or before T. All use FastAPI's validation-error format.

**Metrics** (`GET /metrics`): `pathtrack_predict_requests_total` (by route and status), `pathtrack_decisions_total` (by `decision`), `pathtrack_inference_seconds` (both models together) and `pathtrack_predicted_mbps` (histograms).

**Settings** (all optional): `PORT`, `PATHTRACK_MODEL`, `PATHTRACK_RESULTS`, `PATHTRACK_EXAMPLES`.

## Deployment

One container image serves every target.

- **AWS Lambda:** the image with the Lambda Web Adapter, in `us-east-1`, behind a Function URL (auth `NONE`, reserved concurrency 5). Terraform and the deploy steps are in [`terraform/`](../terraform/README.md). `make ecr-push` builds the image for the Lambda's architecture (`LAMBDA_ARCH`, default `arm64`) and pushes it. CI can do the same on merges to `main` once the maintainer turns it on ([Publish from CI](../terraform/README.md#publish-from-ci)); deploying stays manual. **CloudFront + ACM** serves it at `pathtrack.jennasrunbooks.com`: the Function URL is the origin, all HTTP methods are allowed, and only `/` is cached, for 5 minutes. CloudFront sends the Function URL's own domain as `Host`, not the viewer's. Live since Dec 24, 2026.
- **Kubernetes on kind:** the same image on a local cluster, run by the maintainer. `make deploy-kind` installs three pinned Helm releases: metrics-server, kube-prometheus-stack, and the chart in [`helm/`](../helm/README.md) (Deployment, Service, HPA with 1 to 5 pods at 60% CPU, Grafana dashboard). Prometheus scrapes each pod's `/metrics`. `make loadtest` runs [`loadtest/job.yaml`](../loadtest/job.yaml) inside the cluster to make the HPA add pods.
- **Local Docker:** `make docker-build docker-run`, then http://localhost:8080. `make docker-check` prints the image's size and packages.

**The image** (`Dockerfile`): a builder stage installs the runtime dependency group with uv; the final stage gets that environment, `predict.py`, `models/`, `web/` and `examples/`. Base images are pinned by digest. It runs `python predict.py` as user 10001 on `$PORT`. The Lambda Web Adapter sits in `/opt/extensions/`, where only Lambda starts it; it waits for `/healthz` before forwarding requests. `make docker-build` passes `--provenance=false`, because Lambda rejects images with BuildKit's default attestations.

## CI

[`ci.yaml`](../.github/workflows/ci.yaml) runs on every pull request and on pushes to `main`. On a pull request, its `changes` job looks at the changed files and starts only the jobs they affect:

| Job | Runs | Started by changes to |
|---|---|---|
| `lint` | lockfile check, `make lint`, `make typecheck` | Python files, notebooks, dependencies |
| `test` | `make test` | `src/`, `tests/`, `train.py`, `predict.py`, `data/`, `models/`, `examples/`, dependencies |
| `docker` | builds the image, never pushes it | `Dockerfile`, `.dockerignore`, `src/`, `predict.py`, `models/`, `web/`, `examples/`, dependencies |
| `terraform` | `make tf-check` (no credentials, no plan) | `terraform/` |
| `helm` | `make helm-lint` | `helm/` |

Every job runs on pushes to `main`, with the `full-ci` label, and when CI itself, the `Makefile` or `.python-version` changes. **`ci-ok`** is the one required check: it fails if any job failed or was cancelled, or if the PR has the `do-not-merge` label.
