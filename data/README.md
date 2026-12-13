# Data

PathTrack trains and evaluates on M-Lab ndt7 download tests, committed here as Parquet so that reviewers never need BigQuery. Citation and license: [ATTRIBUTION.md](ATTRIBUTION.md).

> **Status:** the query and `make extract` are in place (plan line 4). Row counts and checksums are filled in after the maintainer's extract run.

## Files

| File | Rows | Committed |
|---|---|---|
| `pathtrack_tests.parquet` | one per test | yes (plan line 4) |
| `pathtrack_snapshots.parquet` | one per server measurement, first 3 s only | yes (plan line 4) |
| `SHA256SUMS` | checksums of the two files above | yes (plan line 4) |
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
- **Per T, not at extract time:** tests with fewer than 2 snapshots at or before T are excluded at that T only, and the share excluded is reported per T.

## Sampling

A deterministic hash sample per day: after the filters, `ORDER BY FARM_FINGERPRINT(id) LIMIT @per_day`, with `@per_day` = 4,000 by default, so each day keeps exactly 4,000 tests (about 110k in total). The same day and limit always give the same tests, as long as M-Lab doesn't reprocess that day's partition.

## Units

As extracted, M-Lab mixes units: `TCPInfo` times and RTTs are µs, `a.MinRTT` is ms, and `BBRInfo.BW` and `DeliveryRate` are bytes/s. `src/pathtrack/data.py` converts them once, to seconds, ms and Mbps.

## Query

[`sql/extract.sql`](../sql/extract.sql), run once per day by `make extract` ([`src/pathtrack/extract.py`](../src/pathtrack/extract.py)) with two query parameters: `@day` (`DATE`, the `date` partition) and `@per_day` (`INT64`, default 4,000).

- **Source:** `measurement-lab.ndt.ndt7`, one partition per query.
- **Columns:** only the leaf columns in spec §3.3. The query never reads `raw`, `raw.Download` or a whole `ServerMeasurements` element, because BigQuery bills by the columns referenced.
- **Snapshots:** `raw.Download.ServerMeasurements` with `TCPInfo.ElapsedTime` ≤ 3,000,000 µs, ordered by time; plus each test's final `ElapsedTime` and `BytesAcked`, taken from its last measurement.
- **Download tests only:** a test with no download measurements has no final `ElapsedTime`, and the filter drops it.
- **Cost guards** (in `extract.py`, checked by `tests/test_extract.py`): every `bq` call passes `--project_id=measurement-lab`, `--use_legacy_sql=false` and `--maximum_bytes_billed`. Each day is dry-run first, and the run stops if the scan is over `--max-gb` (default 60). Results go to `data/raw/<day>.json`, never to a BigQuery table.
- **Bytes scanned:** about 39.8 GB per day in the go/no-go dry run (spec §3.5). _TBD: per-day figures from the maintainer's run._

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

_TBD (after the maintainer's extract run):_ tests and snapshots in all, and tests per split.

## Checksums

`make data` runs `python -m pathtrack.checksums data`: it checks every file listed in `SHA256SUMS` and fails if a `*.parquet` file here isn't listed. The file uses `sha256sum` format, so `cd data && sha256sum -c SHA256SUMS` works too.

_TBD (after the maintainer's extract run):_ contents of `SHA256SUMS`.
