# Data

PathTrack trains and evaluates on M-Lab ndt7 download tests, committed here as Parquet so that reviewers never need BigQuery. Citation and license: [ATTRIBUTION.md](ATTRIBUTION.md).

**In short:** 112,000 tests (4,000 a day for 28 days) and their 998,689 snapshots, 34 MB of Parquet in all, extracted on Dec 14, 2026.

## How these files are built

**The raw material.** In an M-Lab speed test, one of M-Lab's servers sends data to the user over a single TCP connection for about 10 seconds. While it sends, the server snapshots the connection's kernel state, aiming for about four times a second: what `ss -ti` would show (bytes acknowledged, RTT, congestion window, retransmissions, BBR's bandwidth estimate). M-Lab publishes every test, with its snapshots and final average speed, in BigQuery: about 6.4 million rows a day.

**The extract, one day at a time** ([`sql/extract.sql`](../sql/extract.sql), run by `make extract`):

1. **Read only the needed columns.** BigQuery bills by the columns read, not the rows. One day cost 9.7 GB on average (8.1–11.2 GB), 271.9 GB for all 28 days.
2. **Filter.** Keep download tests that ran their full length or stopped at M-Lab's 250 MB cap; drop tests the user cut short and tests with no recorded speed. On Oct 26, 2026, the maintainer's one-day count query (run Dec 14) went from 6.4 million rows to 3.7 million downloads to 2.5 million usable tests.
3. **Sample 4,000 tests per day, repeatably:** sort by a hash of the test ID and take the first 4,000, so the same run always picks the same tests.
4. **Keep only what the model may use:** each test's first 3 seconds of snapshots (the inputs) and its final average speed (the target), plus its final duration and bytes for the filter. That's 8.9 snapshots per test on average.
5. **Cache each day** as `raw/<day>.json` (gitignored), so an interrupted run resumes where it stopped.
6. **Write two Parquet files:** one row per test (4.4 MB) and one row per snapshot (29.7 MB).
7. **Write `SHA256SUMS`.** `make data` re-hashes the files to show they're the ones extracted.

## Files

| File | Rows | Committed |
|---|---|---|
| `pathtrack_tests.parquet` | 112,000, one per test (4.4 MB) | yes |
| `pathtrack_snapshots.parquet` | 998,689, one per server measurement in the first 3 s (29.7 MB) | yes |
| `SHA256SUMS` | checksums of the two files above | yes |
| `raw/` | per-day JSON from BigQuery | no (gitignored) |

`make data` checks the committed files against `SHA256SUMS`. `make extract` rebuilds them and runs only on the maintainer's host, because it needs M-Lab access.

## Window and splits

28 days, **Oct 26–Nov 22, 2026** (spec §3.6). Splits are by date, plus a set of held-out networks:

| Split | Dates | Use |
|---|---|---|
| train | Oct 26–Nov 8 | fitting; standardization statistics |
| validation | Nov 9–15 | tuning and model choice |
| test | Nov 16–22 | final table, used once |
| ASN hold-out | 10% of client ASNs, removed from all three | final table, used once |

The window ends before Thanksgiving week (Nov 23–29) so the test week reflects ordinary traffic. Splits are made only in `src/pathtrack/evaluation.py`; there are no random splits.

## Filters

From the feasibility sample (spec §3.4); applied in `sql/extract.sql` and `src/pathtrack/data.py`:

- **Keep** full-length tests (final `ElapsedTime` 9–15.5 s) and early exits (final `BytesAcked` ≥ 240 MB).
- **Drop** other short tests: the client or user cut them off, so they have no real final throughput.
- **Drop** zero or missing targets (`a.MeanThroughputMbps`); a 0 there means "missing".
- **Per T, not at extract time** (in `src/pathtrack/data.py`), each counted and reported per T:
  - tests with fewer than 2 snapshots at or before T are excluded at that T only;
  - tests already over at T (final `ElapsedTime` ≤ T) are excluded at that T, since there's nothing left to predict.

## Sampling

A deterministic hash sample per day: after the filters, `ORDER BY FARM_FINGERPRINT(id) LIMIT @per_day`, with `@per_day` = 4,000 by default, so each day keeps exactly 4,000 tests (112,000 in total). The same day and limit always give the same tests, as long as M-Lab doesn't reprocess that day's partition.

## Units

As extracted, M-Lab mixes units: `TCPInfo` times and RTTs are µs, `a.MinRTT` is ms, and `BBRInfo.BW` and `DeliveryRate` are bytes/s. `src/pathtrack/data.py` converts them once, to seconds, ms and Mbps (`RAW_TO_CANONICAL`):

| Raw column (M-Lab units) | Canonical column | Conversion |
|---|---|---|
| `t_us` | `t_s` | ÷ 10⁶ |
| `bytes_acked` | `bytes_acked` | unchanged |
| `rtt_us`, `rttvar_us`, `minrtt_us` | `rtt_ms`, `rttvar_ms`, `min_rtt_ms` | ÷ 1,000 |
| `snd_cwnd` | `cwnd` | unchanged (packets) |
| `total_retrans`, `bytes_retrans` | `total_retrans`, `bytes_retrans` | unchanged |
| `ca_state` | `ca_state` | unchanged (enum 0–4) |
| `rwnd_limited_us`, `sndbuf_limited_us`, `busy_time_us` | `rwnd_limited_s`, `sndbuf_limited_s`, `busy_s` | ÷ 10⁶ |
| `delivery_rate_Bps`, `bbr_bw_Bps` | `delivery_rate_mbps`, `bbr_bw_mbps` | × 8 ÷ 10⁶ |
| `bbr_minrtt_us` | `bbr_min_rtt_ms` | ÷ 1,000 |

## Query

[`sql/extract.sql`](../sql/extract.sql), run once per day by `make extract` ([`src/pathtrack/extract.py`](../src/pathtrack/extract.py)) with two query parameters: `@day` (`DATE`, the `date` partition) and `@per_day` (`INT64`, default 4,000).

- **Source:** `measurement-lab.ndt.ndt7`, one partition per query.
- **Columns:** only the leaf columns in spec §3.3. The query never reads `raw`, `raw.Download` or a whole `ServerMeasurements` element, because BigQuery bills by the columns referenced.
- **Snapshots:** `raw.Download.ServerMeasurements` with `TCPInfo.ElapsedTime` ≤ 3,000,000 µs, ordered by time; plus each test's final `ElapsedTime` and `BytesAcked`, taken from its last measurement.
- **Download tests only:** a test with no download measurements has no final `ElapsedTime`, and the filter drops it.
- **Cost guards** (in `extract.py`, checked by `tests/test_extract.py`): every `bq` call passes `--project_id=measurement-lab`, `--use_legacy_sql=false` and `--maximum_bytes_billed`. Each day is dry-run first, and the run stops if the scan is over `--max-gb` (default 60). Results go to `data/raw/<day>.json`, never to a BigQuery table.
- **Bytes scanned** (run of Dec 14, 2026): 9.7 GB per day on average, from 8.1 GB (Nov 8) to 11.2 GB (Nov 12), with less on weekends; 271.9 GB for all 28 days. The go/no-go query read 39.8 GB for one day (spec §3.2).

### Rebuilding (maintainer only)

On the host, with a Google account in M-Lab Discuss and the `bq` CLI:

```bash
UV_PROJECT_ENVIRONMENT=.venv-mac make extract   # MAX_GB=… and PER_DAY=… override the defaults
```

It pulls each day into `data/raw/` (gitignored), printing bytes scanned and rows per day. A re-run skips days whose raw file exists, so delete `data/raw/<day>.json` to pull a day again. It then writes both Parquet files and `SHA256SUMS`.

## Columns

Units are M-Lab's, as extracted; `src/pathtrack/data.py` converts them. `Bps` means bytes per second.

**`pathtrack_tests.parquet`**, one row per test, sorted by `date`, then `id`:

| Column | Type | Source | Units / notes |
|---|---|---|---|
| `id` | string | `id` | test key |
| `date` | date | `date` | partition date (UTC); the time split |
| `mean_throughput_mbps` | float | `a.MeanThroughputMbps` | Mbps; **target**; always > 0 |
| `a_min_rtt_ms` | float | `a.MinRTT` | ms; end of test, EDA only (leaks) |
| `a_loss_rate` | float | `a.LossRate` | fraction; end of test, EDA only (leaks) |
| `asn` | int, nullable | `client.Network.ASNumber` | ASN hold-out; not a feature |
| `country` | string, nullable | `client.Geo.CountryCode` | ISO 3166-1 alpha-2 |
| `n_meas` | int | count of `ServerMeasurements` with an `ElapsedTime` | whole test; EDA only |
| `n_snap_3s` | int | computed | snapshots kept (first 3 s) |
| `final_elapsed_us` | int | last `TCPInfo.ElapsedTime` | µs; test-length filter only (leaks) |
| `final_bytes_acked` | int | last `TCPInfo.BytesAcked` | bytes; test-length filter only (leaks) |

**`pathtrack_snapshots.parquet`**, one row per server measurement in the first 3 s, sorted like the tests, then by `t_us`. Every column but `id` is a nullable int:

| Column | Source | Units |
|---|---|---|
| `id` | test `id` | joins to the tests file |
| `t_us` | `TCPInfo.ElapsedTime` | µs since test start, ≤ 3,000,000 |
| `bytes_acked` | `TCPInfo.BytesAcked` | bytes, cumulative |
| `rtt_us`, `rttvar_us`, `minrtt_us` | `TCPInfo.RTT`, `RTTVar`, `MinRTT` | µs |
| `snd_cwnd` | `TCPInfo.SndCwnd` | packets |
| `ca_state` | `TCPInfo.CAState` | Linux congestion-avoidance state enum |
| `total_retrans`, `bytes_retrans` | `TCPInfo.TotalRetrans`, `BytesRetrans` | packets, bytes; cumulative |
| `rwnd_limited_us`, `sndbuf_limited_us`, `busy_time_us` | `TCPInfo.RWndLimited`, `SndBufLimited`, `BusyTime` | µs, cumulative |
| `delivery_rate_Bps` | `TCPInfo.DeliveryRate` | bytes/s |
| `bbr_bw_Bps` | `BBRInfo.BW` | bytes/s (not bits) |
| `bbr_minrtt_us` | `BBRInfo.MinRTT` | µs |

## Row counts

From the extract of Dec 14, 2026, after the filters and the sample. Every day returned the full 4,000 tests, and no test ID appears twice.

| Split | Dates | Days | Tests | Snapshots (first 3 s) |
|---|---|---|---|---|
| train | Oct 26–Nov 8 | 14 | 56,000 | 500,344 |
| validation | Nov 9–15 | 7 | 28,000 | 249,667 |
| test | Nov 16–22 | 7 | 28,000 | 248,678 |
| **all** | Oct 26–Nov 22 | 28 | **112,000** | **998,689** |

These are by date only. The ASN hold-out (10% of ASNs) is drawn in `src/pathtrack/evaluation.py` (plan line 5) and removed from all three splits, so the final split sizes are smaller.

- **Test length:** 94,399 tests ran the full 9–15.5 s; 17,601 are shorter early exits that reached 240 MB. (Another 11,270 full-length tests also reached 240 MB.)
- **Missing values:** `asn` is missing for 45 tests and `country` for 34. No snapshot value is missing.
- **Networks:** 6,199 distinct ASNs, 179 countries.

## Checksums

`make data` runs `python -m pathtrack.checksums data`: it checks every file listed in `SHA256SUMS` and fails if a `*.parquet` file here isn't listed. The file uses `sha256sum` format, so `cd data && sha256sum -c SHA256SUMS` works too.

```text
52417b3f2db847cfd2f78e3c1a5a18ee7524423a57d4be7c72f2d71c5e6c28f5  pathtrack_snapshots.parquet
d07c94c92f9f729a0b9276b603df2d8fd5ce19ed7d825354fd94dafd6bcf81b7  pathtrack_tests.parquet
```
