# Decisions

Dated record of PathTrack decisions. Newest at the bottom.

## 2026-12-11: GO on PathTrack (plan line 1)

**Decision:** build the capstone on M-Lab ndt7 download tests, reading the snapshot series from `measurement-lab.ndt.ndt7`. Target Capstone 1 (Jan 4, 2027); Capstone 2 (Jan 18) is the fallback.

**Evidence** (`spike/`, 1,000 tests from 2025-06-01):
- Access works with Jenna's personal account (M-Lab Discuss); queries bill to `measurement-lab`; no billing account on our side.
- One day of the needed columns scans 39.8 GB (0.36% of the 10 TiB daily quota).
- Median 17 snapshots per test, median gap 299 ms; 55% of tests have ≥ 3 snapshots before 1 s.
- "Throughput so far" baseline: median relative error 48% / 25% / 16% at T = 1 / 2 / 3 s.
- 42.5% of tests are shorter than 9 s; only 50 of 425 were 250 MB early exits.

**Consequences:**
- Use `ndt7`, not `tcpinfo`: M-Lab's ETL keeps only every 10th snapshot in `tcpinfo`.
- Model the raw, unevenly spaced snapshots with Δt as an input; no fixed resampling grid.
- Keep full-length tests and early exits; drop other short tests (no real final throughput).
- T = 1 s is the headline; T = 2 s the trade-off point. T = 0.5 s dropped (too few snapshots).
- Work through the holidays; no holiday break.

## 2026-12-11: Spec open questions answered

- **Data window:** Nov 2–29, 2026. Superseded Dec 12 (below).
- **Served model:** whichever model has the lowest validation MdRE at T = 1 s (T = 2 s as tie-break), neural network or not. Exported to ONNX either way.
- **SageMaker:** Could-tier. After submission, or before it only if every Must and Should line is done with time to spare.
- **Name:** PathTrack, to fit the *Track suite (ConsoleTrack, FaultTrack).

## 2026-12-12: Data window a week earlier, region, custom domain

- **Data window:** Oct 26–Nov 22, 2026 (train Oct 26–Nov 8, validation Nov 9–15, test Nov 16–22). Moved a week earlier so Thanksgiving week (Nov 23–29; Thanksgiving Nov 26) isn't the test set: US home, travel and mobile traffic shifts that week, and a worse test score couldn't be told apart from a holiday effect. Considered keeping Nov 23–29 as an extra stress set; not taken.
- **AWS region:** `us-east-1`. CloudFront only accepts ACM certificates from `us-east-1`, so the Lambda lives there too: one region, one provider. No course requirement on region.
- **Custom domain:** `pathtrack.jennasrunbooks.com`, via ACM + CloudFront in front of the Lambda Function URL, DNS at Namecheap. Should tier in plan line 12; the raw Function URL stays the Must-tier test URL and fallback.
- **Function URL auth stays `NONE`.** Origin Access Control would force a signed payload hash on every `POST /predict` and break the plain `curl` demo. Reserved concurrency 5 caps the cost of bypassing CloudFront. Logged as an accepted gap.

## 2026-12-12: Plain Helm, no Helmfile

- **Decision:** deploy to kind with plain Helm: `make deploy-kind` installs three pinned releases (metrics-server, kube-prometheus-stack, the `pathtrack` chart).
- **Why:** one environment and three releases don't need Helmfile. It's one less tool for the agents, CI and the Mac host, and plan line 13 is the first thing cut if time runs short. Helmfile can come back if the Could-tier EKS deploy or a fuller observability stack (Loki, Tempo) is added later.
- **Also added:** metrics-server, which kind doesn't ship and the HPA needs (with `--kubelet-insecure-tls` on kind).

## 2026-12-13: Dedicated AWS account, Terraform state in S3

- **Account:** a dedicated `pathtrack` spoke account in Jenna's AWS Organization, used through an AWS CLI profile named `pathtrack`. Keeps PathTrack's resources, costs and permissions separate from everything else.
- **State:** S3 in that account (`pt-tfstate-<suffix>`, key `pathtrack/terraform.tfstate`), with S3-native locking (`use_lockfile = true`) instead of a DynamoDB table. Created once by `scripts/bootstrap-state.sh` (`make bootstrap`): versioned, SSE-S3, public access blocked, bucket-owner-enforced, TLS-only, and it never prints the account ID. Terraform doesn't manage its own state bucket.
- **Settings:** from a gitignored `.env` (`AWS_PROFILE`, `AWS_REGION`, `NAME_SUFFIX`, `BUDGET_EMAIL`). `make tf-init` passes the backend bucket and region; `make tf-plan` / `tf-apply` pass `TF_VAR_*`. No `backend.hcl` or `tfvars` files. Agents still only run `validate` with `-backend=false`.

## 2026-12-13: Lambda on arm64

- **Decision:** the Lambda function uses the `arm64` architecture (Graviton).
- **Why:** the image is built on the maintainer's Apple Silicon Mac, which builds arm64 natively, so there's no cross-build; arm64 Lambda is also cheaper per GB-second. ONNX Runtime ships Linux arm64 wheels.

## 2026-12-15: ASN hold-out reported with and without its largest ASN

- **Finding:** on the full extract, the hash picks 601 ASNs (10,802 tests) for the hold-out, and AS7922 alone has 3,467 of those tests (32%).
- **Decision:** keep the hash rule unchanged, and report hold-out results both with and without the largest ASN.
- **Not taken:** a rule that caps any one ASN's share of the hold-out. It would change the split and add a rule to explain, and reporting both numbers already shows how much one ISP moves the result.

## 2026-12-15: MinRTT sentinel, limited fractions, baselines on every set

- **`MinRTT` sentinel:** the EDA found 31 early snapshots with `MinRTT` and `BBRInfo.MinRTT` = 2³² − 1 µs ("no RTT sample yet"). `data.py` sets them to 0, the same "missing" convention as BBR's bandwidth, rather than adding a flag column. It never reaches the aggregate features, but it would wreck the GRU's standardization of `min_rtt`, so the fix lands before plan line 8.
- **Limited fractions:** `rwnd_limited_frac` and `sndbuf_limited_frac` are clipped to 1 (187 snapshots have more limited time than elapsed time).
- **Baseline B fallback:** where BBR has no estimate yet (`bbr_bw` = 0), baseline B uses baseline A (3 rows in all), so A and B are scored on the same tests.
- **Baselines on every set:** baselines A and B are reported on the test split and the ASN hold-out in the EDA, since nothing is fitted or chosen from them. Trained models are still scored there only once, in the final table.

## 2026-12-17: Classic models tuned; gate passed (plan line 7)

All numbers are validation MdRE at T = 1 / 2 / 3 s; nothing here touches the test split or the ASN hold-out.

- **Gate passed:** XGBoost 20.8% / 12.5% / 9.7% against baseline A's 36.7% / 19.7% / 13.6%, so 16.0 points lower at T = 1 s. PathTrack stays on Capstone 1.
- **Inputs:** the 26 aggregate features plus the top-30 country one-hot, through `features.encode` with training-split statistics (the encoding serving will use). One model over stacked T = 1, 2, 3 rows, with `T` as a feature.
- **Selection rule for hyperparameters:** lowest validation MdRE at T = 1 s, T = 2 s as tie-break, the same rule that picks the served model.
- **Ridge:** `alpha` = 1,000 from 0.01–100,000; anything from 0.01 to 1,000 is within 0.2 points (29.5–29.7% at T = 1 s). Result 29.5% / 20.8% / 17.8%.
- **XGBoost loss:** `reg:absoluteerror` on `log(Mbps)`, which fits the conditional median, as the metric does. At the starting settings it beat `reg:squarederror` at every T (20.8% vs 22.6% at T = 1 s). `reg:pseudohubererror` was tried in a scratch run and diverged; not pursued.
- **XGBoost hyperparameters:** `learning_rate` 0.1, `max_depth` 8, `min_child_weight` 1, `n_estimators` 322 (early stopping on validation log-scale MAE, patience 50, cap 5,000), `tree_method` `hist`, `random_state` 42.
- **Staged search, not the full grid:** the notebook tunes `max_depth` {4, 6, 8, 10} × `min_child_weight` {1, 10, 100} at learning rate 0.1, then learning rate {0.03, 0.1, 0.3}: 15 fits, about 3 minutes. A full 36-fit grid run outside the notebook (11 minutes) found 0.03 / 8 / 10 at 20.6% at T = 1 s, 0.13 points better than the staged pick. That is within noise, so the notebook keeps the staged search a reviewer can re-run quickly.
- **Known weak spot:** under 10 Mbps at T = 1 s, XGBoost (55.6%) is worse than baseline A (46.0%); it's level by T = 2 s. Plan line 8 should report the same bucket for the MLP and GRU.

## 2026-12-17: Which T a live request uses

- **Decision:** `POST /predict` uses the largest T in {1, 2, 3} s at or before the latest measurement's `ElapsedTime`, and ignores measurements after it. It returns 422 with a clear message if the latest measurement is under 1 s, or if fewer than 2 snapshots fall at or before T. The response adds `T_s` (the cut used), and `expected_error` is the validation error at that T.
- **Why:** the model is trained and scored only at T = 1, 2, 3 s, with these same exclusions (spec §3.4), so the API never predicts for an input the model wasn't scored on.
- **Lands in:** plan line 10, when the trained model replaces the stub. Found while reviewing the API skeleton (#25), where the stub answers any input.

## 2026-12-17: API checked against M-Lab's documented message shape, not live captures

- **Decision:** plan line 10 checks the API's request models against the "Measurement message" example in M-Lab's ndt7 protocol spec, plus the archived measurements in our Parquet. The maintainer doesn't capture live speed tests.
- **Why:** the archive's `raw.Download.ServerMeasurements` holds the same messages the server sends, so field names and units already match; the spec example catches spelling and type mismatches at no cost.
- **Found:** the spec's example `TCPInfo` shows 11 fields and no `BBRInfo`. The model also needs `SndCwnd`, `TotalRetrans`, `CAState` and `DeliveryRate`, which M-Lab servers send and archive. The API returns a 422 naming any missing field, and the README says it needs the full `TCP_INFO`.
- **Not claimed:** that the API was tested against a live ndt7 client.

## 2026-12-17: Neural networks trained; XGBoost is the served model (plan line 8)

All numbers are validation MdRE at T = 1 / 2 / 3 s; nothing here touches the test split or the ASN hold-out.

- **Served model: XGBoost** (the plan line 7 settings), at 20.8% / 12.5% / 9.7%. It has the lowest MdRE at T = 1 s, so the T = 2 s tie-break isn't needed. `train.py` (plan line 9) exports it with `onnxmltools`.
- **GRU, second:** 21.1% / 12.2% / 9.7% (learning rate 1e-3, hidden size 32, no extra layer, no dropout), and 21.1% ± 0.1 at T = 1 s over seeds 42–44. It beats XGBoost at T = 2 s and has a lower p90 at T = 1 s (89.6% vs 92.2%), but the rule ranks T = 1 s first. Its gap to XGBoost (0.3 points) is larger than its seed spread.
- **MLP, third:** 21.2% / 13.3% / 10.5% (learning rate 1e-2, 64 units, one hidden layer, no dropout); 21.5% ± 0.4 at T = 1 s over 3 seeds.
- **Loss:** Huber with `delta` = 0.1 on `log(Mbps)`, picked on the MLP (21.3% vs 22.9% at T = 1 s for the default 1.0) and kept for both networks. Same reason as XGBoost's absolute error: the metric is a median.
- **Variation table, staged:** learning rate, then inner-layer size, extra layer, dropout, each from the previous stage's best (about 10 runs per network instead of the 36 and 54 of a full grid). Every value in spec §5.2 is run. Dropout and the extra layer hurt both networks: with 145,388 training rows, neither overfits.
- **GRU inputs:** the 19 standardized sequence columns as a packed sequence, plus `T` and the country one-hot joined to the last hidden state before the output layer.
- **Training:** Adam, batches of 512, at most 40 epochs, early stopping on the selection key (MdRE at T = 1 s, then 2 s) with patience 5, best epoch kept. PyTorch runs on 2 threads: faster than 12 for these small layers, and a fixed thread count should keep results the same on other machines (repeat runs here are identical; not checked on another machine). Section 4 takes 29 minutes; the whole notebook about 33.
- **Sequence standardization:** `fit_feature_spec` now pools each training test's longest kept cut once (from the #21 QA review), so the 906 training tests already over by 3 s count (887 of them are kept at T = 1 or 2 s). Aggregate statistics, and so the classic models' results, are unchanged.
- **Not done, and could change the ranking:** the tuned GRU's best epoch was 38 of 40, so it was still improving slowly. A longer limit might close part of the 0.3-point gap; it wasn't tried, to keep the notebook near half an hour.
- **Weak spot, still open:** under 10 Mbps at T = 1 s every learned model is worse than baseline A (46.0%): GRU 49.1%, MLP 55.2%, XGBoost 55.6%.

## 2026-12-21: MLflow tracking and the early-stop head (plan line 8, Should)

All numbers are on validation; nothing here touches the test split or the ASN hold-out. `train.py` (plan line 9) doesn't include the head, so there is no test-split figure yet.

- **MLflow:** the notebook's existing run helpers log every ridge, XGBoost, MLP and GRU tuning run (47) with its settings and per-T metrics; no extra training. The store is local files in `mlruns/` (gitignored), as the spec says. MLflow 3.18 has that store in maintenance mode and refuses it unless `MLFLOW_ALLOW_FILE_STORE=true`, so the notebook sets it, and turns off MLflow's telemetry.
- **Early-stop head:** an XGBoost classifier on the same 57 inputs, predicting "XGBoost's error at T is within ±15%". It reuses the regressor's tuned settings, with early stopping on validation log loss (117 trees). Depth 4 and 6 were tried in a scratch run and gave the same results to within 0.5 points of bytes saved.
- **Labels from cross-fitted predictions:** 5 blocks of consecutive training dates (`evaluation.date_folds`), 322 trees. In-sample labels would be too optimistic: 48.9% within ±15% at T = 1 s, against 41.2% cross-fitted and 41.5% on validation.
- **Bytes saved is pooled:** 1 − total bytes sent / total bytes of the full tests, which appears to be how TurboTest computes its headline. The mean per test is reported too, and is lower (58.4% vs 78.7% at the chosen threshold), because the head stops fast tests first and they hold most of the bytes. On that per-test mean, a fixed stop at 2 s saves more (80.8%), so the head's advantage is in total bytes.
- **Bytes at the last snapshot understate a real stop** (see the Dec 22 entry). Estimating bytes at exactly T, on a straight line to the next snapshot, or to the end of the test where the data has no later snapshot (always at 3 s), changes bytes saved to 76.4% for the head at 0.49, 84.8% / 75.6% / 62.7% for a fixed T = 1 / 2 / 3 s, and 88.1% for the TurboTest point. Errors don't change, and neither does the comparison with a fixed 2 s; the threshold rule would give 0.50 instead of 0.49. Computed in a scratch run. The README should quote these figures or state the difference.
- **Threshold rule:** the strictest threshold (step 0.01) that saves at least the bytes that stopping every test at T = 2 s saves. That gives 0.49: 78.7% of bytes saved, with 33.1% of stopped tests over 15% error, against 78.3% and 45.2% for the fixed stop.
- **Next to TurboTest** (about 92% of bytes at 19% median error, ε = 15): 90.6% of bytes at 18.8% median error, at threshold 0.11. Not a claim to match it: the data, training size, test set and stopping points differ (spec §5.4). At that threshold the head stops about 90% of tests at their first usable T, and 56.8% of the stops miss by more than 15%.
- **Not served:** the API's `decision` stays `null`.

## 2026-12-22: Served model exported; every model scored on the test split (plan line 9)

- **Final numbers** (MdRE at T = 1 / 2 / 3 s, from `web/results.json`), scored with every setting already fixed; nothing was chosen from them:

  | Model | Validation | Test (Nov 16–22) | ASN hold-out | Hold-out without AS7922 |
  |---|---|---|---|---|
  | **XGBoost (served)** | 20.8% / 12.5% / 9.7% | **21.0% / 12.8% / 10.0%** | 15.3% / 9.3% / 7.3% | 18.4% / 11.3% / 8.6% |
  | GRU | 21.1% / 12.2% / 9.7% | 21.2% / 12.4% / 9.7% | 15.1% / 9.1% / 7.9% | 18.6% / 10.8% / 8.9% |
  | MLP | 21.2% / 13.3% / 10.5% | 21.5% / 13.4% / 10.8% | 15.9% / 9.7% / 8.0% | 19.1% / 12.1% / 9.5% |
  | Ridge | 29.5% / 20.8% / 17.8% | 29.7% / 20.9% / 17.9% | 23.3% / 17.0% / 15.5% | 26.2% / 19.2% / 17.1% |
  | Baseline A | 36.7% / 19.7% / 13.6% | 36.9% / 20.0% / 13.7% | 28.5% / 14.6% / 10.0% | 30.6% / 16.5% / 11.4% |
  | Baseline B | 41.7% / 38.4% / 37.9% | 42.4% / 38.8% / 38.2% | 33.5% / 32.3% / 32.7% | 37.5% / 34.9% / 34.9% |

- **XGBoost stays the served model.** It was chosen on validation, and it also has the lowest test-split error at T = 1 s. The GRU is slightly better on some of these sets (12.4% vs 12.8% on test at T = 2 s), but changing the choice because of that would turn the test split into a second validation set.
- **The hold-out is easier, not a sign of better generalization:** the baselines are also better there than on the test split. Compare models within one set.
- **Weak spot confirmed on test:** under 10 Mbps the served model is worse than baseline A at T = 1 s (51.7% vs 44.8%) and about level at 2 and 3 s (33.5% vs 32.7%, 26.3% vs 25.5%). In every other bucket it beats baseline A at T = 1 s (23.8% vs 42.1% at 10–100 Mbps).
- **Bytes sent by T** on the test split, median per test: 6.0% / 16.2% / 26.5% of the full test; as a share of all bytes: 8.3% / 21.0% / 31.8%. Counted at the last snapshot at or before T, over the tests kept at that T. **This understates what a real stop at T would send:** at T = 1 s the median test's last snapshot is at 0.82 s. Interpolating to exactly T (test split, tests with a later snapshot) gives a median of about 8.4% at 1 s and 18.9% at 2 s, and 10.8% and 23.7% of all bytes; 3 s can't be checked, because the data stops there. Any bytes-saved claim should use the interpolated figures or state this.
- **Trained on the training split only,** not refitted on train + validation: early stopping needs validation, and `expected_error` is only honest if the model hasn't trained on it.
- **Scored through ONNX Runtime,** so the numbers describe the deployed file. It differs from XGBoost by at most 8.1e-6 in `log(Mbps)` over all 72,905 validation rows (limit 1e-4).
- **Pinning:** the tests retrain XGBoost on the committed data and allow 0.5 points on validation MdRE; scoring the committed ONNX file again must agree to 0.01 points. Ridge, the MLP and the GRU (seed 42) aren't retrained in tests; their committed validation MdRE must be within 0.1 points of the notebook's rounded numbers.
- **`expected_error` is keyed by T,** because the API reports the error at the T each request uses (decision of Dec 17).
- **`model_version` ends in a hash of `model.onnx`,** not a commit: PRs are squash-merged, so a branch commit wouldn't be on `main`.

## 2026-12-22: `country` is an optional request field (plan line 10)

- **Decision:** `POST /predict` accepts an optional two-letter `country` next to `measurements`. Without it, the model input is `country_other`.
- **Why:** country is a model input (spec §4), but ndt7 messages don't carry it.
- **Cost of leaving it out:** on validation, MdRE at T = 1 / 2 / 3 s goes from 20.8% / 12.5% / 9.7% to 21.2% / 12.6% / 9.8%. `expected_error` is measured with the country, so it's slightly optimistic for requests without one. Computed in a scratch run.

## 2026-12-22: Early-stop head scored on the test split (plan line 9, Should)

`train.py` now trains the early-stop classifier as notebook section 5 does, exports it to `models/stop.onnx`, and scores it on every set. Both thresholds were chosen on validation, and nothing was changed after seeing the test split.

- **Final numbers** (`early_stop` in `web/results.json`). Each cell is bytes saved, estimated at exactly T / share of stopped tests with error over 15%:

  | Policy | Validation | Test (Nov 16–22) | ASN hold-out | Hold-out without AS7922 |
  |---|---|---|---|---|
  | **Head, threshold 0.49** | 76.4% / 33.1% | **76.5% / 33.9%** | 80.1% / 28.7% | 77.2% / 31.0% |
  | Head, threshold 0.11 | 88.1% / 56.8% | 88.3% / 57.5% | 88.0% / 49.4% | 87.6% / 54.0% |
  | Every test stopped at 1 s | 84.8% / 58.5% | 84.8% / 59.0% | 84.4% / 50.5% | 83.7% / 55.2% |
  | Every test stopped at 2 s | 75.6% / 45.2% | 75.9% / 45.6% | 75.2% / 37.7% | 75.0% / 42.1% |
  | Every test stopped at 3 s | 62.7% / 38.3% | 63.0% / 38.7% | 62.1% / 31.4% | 61.9% / 35.2% |

- **The validation result holds on test:** at 0.49 the head saves about the same bytes as stopping every test at 2 s (76.5% vs 75.9%), with fewer stops missing by more than 15% (33.9% vs 45.6%). It stops 69.4% of tests. Averaged per test it still saves less than the fixed 2 s (56.3% vs 78.1%).
- **Next to TurboTest** (about 92% of bytes at 19% median error, ε = 15): 88.3% of bytes at 19.0% median error on the test split, at threshold 0.11 (90.8% if bytes are counted at the last snapshot). The median is 19.04%, just over the 19% limit that set the threshold on validation (18.8% there); the threshold stays. Not a claim to match it (spec §5.4).
- **Where the 0.49 threshold works** (test split, by final throughput):

  | Mbps | Tests | Tests stopped | Stops with error > 15% | Share of all bytes |
  |---|---|---|---|---|
  | < 10 | 4,109 | 14.1% | 48.3% | 0.6% |
  | 10–100 | 11,924 | 68.6% | 36.2% | 19.8% |
  | 100–500 | 7,609 | 94.0% | 33.9% | 55.2% |
  | > 500 | 1,687 | 98.5% | 18.0% | 24.3% |

  The head mostly lets slow tests run to the end, where the regressor is weakest, and that costs almost no bytes.
- **Bytes at exactly T** are now computed in the repo (`data.bytes_at_exactly_t`): a straight line from the last snapshot at or before T to the next one, or to the end of the test where the data has no later snapshot (always at 3 s). It's an estimate for reporting and never an input. `web/results.json` has both counts; the README should quote the `_at_t` ones.
- **Tolerances:** the validation figures match the notebook and the estimates of Dec 21 to within rounding (0.05 points). `train.py` stops if a retrained classifier is more than 1 point away; in two scratch runs that multiplied the inputs by 1 + 1e-6 × noise, to imitate another platform's rounding, the largest moves were 0.54 and 0.29 points. No other platform was tested. Tests hold the committed figures to 0.1 points of the notebook's, and `stop.onnx` to within 1e-4 of XGBoost's probability.
- **Not served:** the API's `decision` stays `null`. The served regressor, its scores and `model_version` are unchanged.

## 2026-12-22: Early-stop decision served in `/predict` (plan line 10 follow-up, Should)

This replaces the "Not served" notes in the Dec 21 and Dec 22 early-stop entries. Neither model, the threshold nor `web/results.json` changed.

- **`decision`** is `"stop"` when `models/stop.onnx` gives a probability of at least 0.49, the threshold chosen on validation. A test checks that the API's constant equals `train.STOP_THRESHOLDS[0]`.
- **`confidence` is that probability, not rounded,** so a response can't show 0.49 next to `"continue"`. It's about the prediction (within ±15% of the final speed), not about the decision.
- **The API keeps no state between requests.** The scores in `web/results.json` are for stopping at the first T that reaches the threshold, so a client gets that policy by asking at 1, 2 and 3 s and stopping at the first `"stop"`.
- **`bytes_saved_est`** is `min(predicted_mbps × 10 s, 250 MB)` minus the latest `BytesAcked`, never below 0. Checked in a scratch run on the validation split, counting bytes at the last snapshot at or before T, for tests stopped at their first `"stop"`: the median error is 10% per test, but the total is 22% low (26–29% low over every `"stop"` at a given T), because 14% of validation tests send more than 260 MB and the largest sends 5.3 GB. The field description calls it a rough, low-side estimate.

## 2026-12-24: No PathTrack budget; AWS settings have defaults

This changes the "Settings" and cost parts of the Dec 13 entry.

- **No PathTrack budget.** The AWS Organization's overall budget covers the `pathtrack` account, so a second one would add a setting (`BUDGET_EMAIL`) for little. Given up: an early alert at $5 for this account alone.
- **Only `NAME_SUFFIX` is required in `.env`.** The profile (`pathtrack`) and region (`us-east-1`) have defaults in the Makefile, because the AWS CLI, `docker login` and the S3 backend can't read `variables.tf`. Values left over in the shell are ignored.
- **Reserved concurrency is 5,** the default. A new account's limit can be 10 concurrent executions, and AWS rejects any reservation at that limit; `RESERVED_CONCURRENCY=-1` is for that case. AWS raised this account's limit to 1,000 on Dec 24, so the reservation of 5 is what caps the public URL. Don't remove it.
- **`arm64` stays the default,** with `LAMBDA_ARCH=x86_64` as the fallback if ONNX Runtime fails at startup on arm64 Lambda.

## 2026-12-24: CloudFront caches only `/`, for 5 minutes (plan line 12, Should)

- **Caching is off by default and on for `/`,** instead of on by default with a list of exceptions. The listed paths behave as the spec asks, and an endpoint added later can't be cached by accident.
- **5 minutes, with our own cache policy.** The app sends no `Cache-Control`, so AWS's managed `CachingOptimized` policy would keep an old results page for 24 hours after a deploy.
- **Two applies, with a `CERTIFICATE_ISSUED` setting between them.** The validation record is added by hand at Namecheap, so a single apply would sit waiting for it before showing the record.

## 2026-12-24: The API is live (plan line 12)

- **Live at https://pathtrack.jennasrunbooks.com:** CloudFront and an ACM certificate in front of the Lambda Function URL. The hard gate was Dec 26.
- **Latency, measured once each against the Function URL, from the maintainer's Mac:** 2.5 s for the first request after idle (`/healthz`), 0.17 s warm (`/predict/example/fast`).
- **The live predictions match `examples/README.md`:** `fast` returns 404.53 Mbps and `stop`.

## 2026-12-25: One ONNX Runtime thread per model; load test with k6 (plan line 13)

- **Decision:** `predict.py` loads both models with `intra_op_num_threads = 1`.
- **Why:** by default ONNX Runtime starts a thread per core, and they spin while they wait for work. Each prediction is one row and takes under 1 ms, so the extra threads only burn CPU.
- **Found by the load test,** not the unit tests: predictions were right, but CPU was far too high. Same load both times (120 requests/s for 5 minutes, kind on the maintainer's Mac):

  | | Default threads | One thread |
  |---|---|---|
  | Pods | 5 (the maximum) | 3 |
  | CPU, against the 60% target | about 390% | about 52% |
  | CPU per request, estimated from the HPA figures | about 40 ms | about 3 ms |
  | Requests completed / skipped by k6 / failed | 32,496 / 3,504 / 0 | 36,000 / 0 / 0 |
  | p95 response time | 365 ms | 5.2 ms |

  Only the second run's files are in `docs/images/`.
- **k6, not `hey`:** k6 has an official image, holds a steady request rate when the API slows down, and fails the run if 1% or more of requests fail.
- **Not claimed:** production capacity. The app and the load ran on one laptop, repeating three bundled examples.

## 2026-12-25: Why the archive has fewer snapshots than expected

- **Answer to an open question from the data notes:** the ndt7 server aims for a snapshot every 250 ms on average, about 40 in 10 s, but the archive has a median of 27 per full-length test.
- **Likely cause, from M-Lab's source:** one loop in [`sender.go`](https://github.com/m-lab/ndt-server/blob/main/ndt7/download/sender/sender.go) both sends the data and saves the snapshots. During a slow send, one snapshot waits for the loop, and the [timer](https://github.com/m-lab/go/blob/main/memoryless/memoryless.go) drops any others that come due. The uneven spacing is by design: random gaps of 25 to 625 ms.
- **Our data fits that:** median snapshots per full-length test (at least 9 s) by final speed: 8 under 1 Mbps, 15 at 3–10, 29 at 30–100, 43 over 500. Inferred from the code and this pattern, not confirmed by M-Lab.
- **No change to the model.** It already takes unevenly spaced snapshots. Fewer snapshots may be part of why slow tests are harder to predict; not tested.

## 2026-12-25: ONNX Runtime telemetry off in the image

- **Decision:** the `Dockerfile` sets `ORT_DISABLE_TELEMETRY=1`. ONNX Runtime 1.32.0 sends telemetry to Microsoft by default, and a public API shouldn't do that without us choosing it.
- **Covers** Docker, Lambda and kind, not a local `uv run`.
