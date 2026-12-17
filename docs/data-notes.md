# Data notes

Detail behind [`notebook.ipynb`](../notebook.ipynb) sections 1–2 that reviewers don't need for the rubric but that later plan lines do. Data: *The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22* (Measurement Lab, CC0); see [data/README.md](../data/README.md).

**Where the numbers come from:** the committed Parquet, loaded with `pathtrack.data` and split with `pathtrack.evaluation`, exactly as in the notebook. They were computed by the first version of the notebook in PR #22 (commit [`3fa39af`](https://github.com/jennasrunbooks/pathtrack/blob/3fa39af/notebook.ipynb)), which holds the code for every table here.

## Quirks in the snapshot fields

### When "missing" zeros happen

A zero in `bbr_bw_mbps`, `delivery_rate_mbps` or `rtt_ms` means "no sample yet", and those zeros fall almost entirely in the first quarter second. Share of snapshots that are zero, by snapshot time:

| Snapshot time (s) | Snapshots | `bytes_acked` | `rtt_ms` | `min_rtt_ms` | `delivery_rate_mbps` | `bbr_bw_mbps` |
|---|---|---|---|---|---|---|
| 0–0.25 | 99,005 | 0.2% | 0.0% | 0.0% | 0.3% | 15.3% |
| 0.25–0.5 | 87,482 | 0.0% | 0.0% | 0.0% | 0.0% | 0.5% |
| 0.5–1 | 176,252 | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% |
| 1–2 | 323,943 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 2–3 | 312,007 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

So BBR nearly always has an estimate by T = 1 s: baseline B had to fall back to baseline A in only 3 rows across all sets and T values.

### Three quirks

| Quirk | Snapshots | Tests | Latest `t_s` |
|---|---|---|---|
| raw `MinRTT` = 2³² − 1 µs (now 0 ms) | 31 | 31 | 0.626 s |
| `rtt_ms` = 0 | 31 | 31 | 0.626 s |
| `busy_s` > `t_s` | 983,203 | 111,687 | 3.000 s |
| `rwnd_limited_s` > `t_s` | 187 | 121 | 2.769 s |

- **MinRTT sentinel.** `TCPInfo.MinRTT` (and `BBRInfo.MinRTT`) is 4,294,967,295 µs, the kernel's "no RTT sample yet", in 31 snapshots. `RTT` is 0 in the same 31 snapshots. `data.py` sets `min_rtt_ms` and `bbr_min_rtt_ms` to 0 there, on both the Parquet and the ndt7 JSON paths: 0 means "missing", as it does for BBR's bandwidth (spec §3.4, [decided Dec 15](decisions.md#2026-12-15-minrtt-sentinel-limited-fractions-baselines-on-every-set)). With `min_rtt` = 0, `rtt_ratio` is 1. Before this fix the sentinel came through as 4,294,967 ms, as if it were a measurement.
- **`BusyTime` runs ahead of `ElapsedTime`** in 98.4% of snapshots. It seems to count from connection setup, before ndt7's clock starts. It isn't a feature, so nothing changes; don't build a busy fraction from it.
- **`RWndLimited` > `ElapsedTime`** in 187 snapshots, so the raw `rwnd_limited_frac` is slightly above 1 in a few tests. `features.py` clips `rwnd_limited_frac` and `sndbuf_limited_frac` to [0, 1].

**Which of these reached a model input before the fix,** counted over the kept tests of all four sets:

| T (s) | Kept tests | Sentinel in the GRU sequence | Sentinel as the last value (aggregate features) | Last `rwnd_limited_frac` > 1 |
|---|---|---|---|---|
| 1 | 102,097 | 9 | 0 | 21 |
| 2 | 110,723 | 22 | 0 | 19 |
| 3 | 109,346 | 26 | 0 | 9 |

The aggregate features (baselines, ridge, XGBoost, MLP) never saw the sentinel. The GRU's sequences did, and 26 values of 4.3 million ms would have dominated the training mean and standard deviation of the sequence's `min_rtt`. Both are now fixed, before plan line 8: `data.py` sets the sentinel to 0 (no flag column; spec §3.4 and the Dec 15 decision), and `features.py` clips both limited fractions to 1. A test checks that the committed data has no sentinel left and no fraction above 1 at any snapshot. The baselines don't use either field, so their numbers don't change.

## Baseline A at T = 1 s vs the go/no-go's 48%

The go/no-go check (spec §3.5) reported baseline A ("throughput so far") at **48%** median relative error at T = 1 s. On the validation split it is **36.7%**, a gap of 11.3 points. The go/no-go:
- scored **full-length tests only**,
- kept tests with **at least one** snapshot at or before T (we require two),
- used one day, **2025-06-01, 575 tests**.

Baseline A's MdRE, scored three ways on validation:

| T (s) | Go/no-go sample (≥ 1 snapshot) | Validation, full-length, ≥ 1 snapshot | Validation, full-length, ≥ 2 snapshots | Validation, all kept tests |
|---|---|---|---|---|
| 1 | 48.0% | 41.9% | 40.2% | 36.7% |
| 2 | 25.0% | 22.8% | 22.5% | 19.7% |
| 3 | 16.0% | 15.8% | 15.7% | 13.6% |

For the 1-snapshot tests, `tput_cum` comes from `features.sequence_features` on the cut snapshots, the same code as every other row.

**The gap at T = 1 s, in three parts:**
1. **Population: 3.5 points** (40.2% → 36.7%). The 36.7% includes early exits, which are fast and easy: 15.1% error above 500 Mbps. On full-length tests alone it is 40.2% (train: 39.4%).
2. **Exclusion rule: 1.7 points** (41.9% → 40.2%). Tests with only one snapshot by 1 s are harder to call.
3. **Different data: the remaining 6.1 points** (48% → 41.9%).
   - The 2026 tests are faster: the median full-length validation test reached 44.0 Mbps, while the whole go/no-go sample had a median of 23.8 Mbps.
   - They have more early snapshots: 66% of tests have at least 3 by 1 s, against 55% in the sample.
   - Both lower the error. Baseline A's error falls with snapshot count (table below) and with speed (the notebook's bucket table).
   - With 575 tests, the sample's median also carries a few points of noise.

Full-length validation tests by snapshot count at T = 1 s:

| Snapshots at or before 1 s | Share of full-length tests | Baseline A MdRE |
|---|---|---|
| 2 | 29.8% | 49.1% |
| 3 | 32.1% | 41.0% |
| 4 | 21.5% | 36.9% |
| 5 or more | 16.6% | 31.0% |

At T = 2 and 3 s the comparable figures agree within 2.2 points (22.8% vs 25%, 15.8% vs 16%). That fits a first-second effect: cadence and the exclusion rule matter most when a test has only 2–3 snapshots.

## Countries by split

Share of each set's tests from the 10 most common client countries overall:

| Country | train | validation | test | asn_holdout | asn_holdout_ex_largest |
|---|---|---|---|---|---|
| IN | 24.7% | 25.5% | 26.3% | 12.0% | 17.7% |
| US | 17.8% | 17.9% | 17.0% | 40.5% | 12.3% |
| GB | 6.6% | 7.2% | 6.8% | 5.4% | 8.0% |
| DE | 5.4% | 5.9% | 6.2% | 5.2% | 7.7% |
| PH | 4.0% | 3.8% | 3.8% | 0.2% | 0.4% |
| ID | 3.5% | 3.1% | 3.2% | 1.8% | 2.6% |
| CA | 3.1% | 3.1% | 3.0% | 1.0% | 1.4% |
| JP | 2.4% | 2.1% | 1.6% | 6.8% | 10.0% |
| BR | 2.6% | 2.5% | 2.7% | 1.8% | 2.6% |
| FR | 2.7% | 2.6% | 2.7% | 0.1% | 0.1% |

![Top 10 client countries: share of tests per time split](images/countries-by-split.png)

The mix is stable across the three weeks: every top-10 country is within 2 points between train, validation and test, so the time split isn't a shift in geography. The hold-out's mix differs: 40.5% US, mostly AS7922, and more Japan. Country is a feature (the top 30 by training count, spec §4); ASN isn't.
