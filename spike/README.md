# Go/no-go spike (Dec 11, 2026)

The feasibility check behind the GO decision in [docs/decisions.md](../docs/decisions.md). Exploratory and not graded: excluded from lint and type checks, and graded code never imports from here.

| File | What it is |
|---|---|
| `feasibility.sql` | BigQuery query: 1,000 ndt7 download tests from 2025-06-01, with their first 3 s of server measurements |
| `feasibility.sh` | Runs the query in the `measurement-lab` project: dry run first, byte cap, results to a local file |
| `feasibility_check.py` | Prints snapshot cadence, test length, data quality, the "throughput so far" baseline at T = 1/2/3 s, cost, and GO / NO-GO |
| `sample_1k.json` | The 1,000-test result the decision was based on |
| `sample_1k.bytes.txt` | Bytes the query scanned (39.8 GB), read by the checker for the cost line |

**Re-running** (needs a Google account in M-Lab Discuss; from the repo root):

```bash
bash spike/feasibility.sh spike/feasibility.sql spike/sample_1k.json
uv run --with pandas --with numpy python spike/feasibility_check.py spike/sample_1k.json
```

The checker alone runs on the committed sample, with no BigQuery access.

**Data:** *The M-Lab NDT Data Set, 2025-06-01.* https://measurementlab.net/tests/ndt. Released by Measurement Lab under CC0 1.0.
