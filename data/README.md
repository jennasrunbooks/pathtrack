# Data

PathTrack trains and evaluates on M-Lab ndt7 download tests, committed here as Parquet so that reviewers never need BigQuery. Citation and license: [ATTRIBUTION.md](ATTRIBUTION.md).

> **Status:** stub. Plan line 4 (extract) adds the query, `make data`, row counts and checksums.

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

A deterministic hash sample per day: after the filters, `ORDER BY FARM_FINGERPRINT(id) LIMIT @per_day`, with `@per_day` = 4,000 by default, so each day keeps exactly 4,000 tests (about 110k in total). The same day and limit always give the same tests.

## Units

As extracted, M-Lab mixes units: `TCPInfo` times and RTTs are µs, `a.MinRTT` is ms, and `BBRInfo.BW` and `DeliveryRate` are bytes/s. `src/pathtrack/data.py` converts them once, to seconds, ms and Mbps.

## Query

_TBD (plan line 4):_ `sql/extract.sql`, bytes scanned.

## Row counts

_TBD (plan line 4):_ tests and snapshots per split, before and after filters.

## Checksums

_TBD (plan line 4):_ contents of `SHA256SUMS`.
