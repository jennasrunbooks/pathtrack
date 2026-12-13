# Data attribution

The Parquet files in this directory are derived from:

> *The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22.* https://measurementlab.net/tests/ndt

```bibtex
@misc{mlab-ndt,
  author       = "{Measurement Lab}",
  title        = "The {M}-{L}ab {NDT} Data Set",
  year         = "(2026-10-26 -- 2026-11-22)",
  howpublished = "\url{https://measurementlab.net/tests/ndt}"
}
```

**License:** Measurement Lab releases the NDT data under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) ("No Rights Reserved"). Redistributing derived files is allowed. PathTrack's code is Apache-2.0 (see [LICENSE](../LICENSE)); that license doesn't cover these files.

**What these files are:** a filtered sample, not the full data set.

- **Source:** ndt7 download tests from the BigQuery view `measurement-lab.ndt.ndt7`.
- **Sampling:** a deterministic hash sample of tests per day.
- **Filters:** full-length tests and 250 MB early exits only; zero or missing targets are dropped (see [README.md](README.md)).
- **Columns:** only the first 3 s of each test's server measurements, plus the final bytes acknowledged and elapsed time used by the test-length filter.
- **Units:** M-Lab's units are kept as extracted; `src/pathtrack/data.py` converts them.

The query and checksums are in [README.md](README.md).
