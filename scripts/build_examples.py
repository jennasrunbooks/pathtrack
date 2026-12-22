"""Rebuild ``examples/{fast,slow,lossy}.json`` from the committed Parquet.

    uv run --group train python scripts/build_examples.py

Picks three real M-Lab tests (CC0; see data/ATTRIBUTION.md) from the test split
and writes each one's measurements from its first 3 s as a ``/predict`` body, in
the ndt7 message shape. Only fields the archive holds are written; nothing is
filled in. It also prints the table rows for ``examples/README.md``.

The choice is a fixed rule that never looks at a prediction, so the examples
aren't picked to flatter the model. Among test-split tests with at least 2
snapshots by 1 s and one at 2 s or later:

- ``fast``: final throughput closest to the 90th percentile
- ``slow``: final throughput closest to the 10th percentile
- ``lossy``: of the 10% with the most retransmission in the first 3 s (bytes
  retransmitted / bytes acknowledged), throughput closest to that group's median
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pathtrack import data, evaluation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples"
WHAT = {
    "fast": "A fast M-Lab download test",
    "slow": "A slow M-Lab download test",
    "lossy": "An M-Lab download test with heavy retransmission",
}


def measurement(row: pd.Series) -> dict[str, object]:
    """One Parquet snapshot as an ndt7 server message (µs, bytes, bytes/s)."""
    message: dict[str, object] = {"Origin": "server", "Test": "download"}
    blocks: dict[str, dict[str, int]] = {"TCPInfo": {}, "BBRInfo": {}}
    for column, (block, key) in data.NDT7_TO_RAW.items():
        blocks[block][key] = int(row[column])
    return message | blocks


def closest(tests: pd.DataFrame, mbps: float) -> pd.Series:
    """The test whose final throughput is nearest ``mbps``; ties go to the first id."""
    gap = (tests["mean_throughput_mbps"] - mbps).abs()
    return tests.assign(gap=gap).sort_values(["gap", "id"]).iloc[0]


def pick(tests: pd.DataFrame, raw: pd.DataFrame) -> dict[str, pd.Series]:
    """The three tests, by the rule in the module docstring."""
    by_id = raw.sort_values(["id", "t_us"]).groupby("id")
    last = by_id.last()
    stats = pd.DataFrame(
        {
            "n_by_1s": raw[raw["t_us"] <= 1_000_000].groupby("id").size(),
            "last_us": last["t_us"],
            "retrans_3s": last["bytes_retrans"] / last["bytes_acked"].clip(lower=1),
        }
    )
    pool = tests.merge(stats, left_on="id", right_index=True)
    pool = pool[(pool["n_by_1s"] >= 2) & (pool["last_us"] >= 2_000_000)]
    mbps = pool["mean_throughput_mbps"]
    lossy = pool[pool["retrans_3s"] >= pool["retrans_3s"].quantile(0.9)]
    return {
        "fast": closest(pool, float(mbps.quantile(0.9))),
        "slow": closest(pool, float(mbps.quantile(0.1))),
        "lossy": closest(lossy, float(lossy["mean_throughput_mbps"].median())),
    }


def main() -> None:
    tests = evaluation.split(data.load_tests())["test"]
    raw = pd.read_parquet(data.DATA_DIR / data.SNAPSHOTS_FILE)
    raw = raw[raw["id"].isin(tests["id"])]
    for name, test in pick(tests, raw).items():
        rows = raw[raw["id"] == test["id"]].sort_values("t_us")
        body = {
            "description": f"{WHAT[name]}, first 3 s. M-Lab NDT, CC0.",
            "test_id": test["id"],
            "country": test["country"] if pd.notna(test["country"]) else None,
            "measurements": [measurement(r) for _, r in rows.iterrows()],
        }
        (OUT / f"{name}.json").write_text(json.dumps(body, indent=2) + "\n")
        print(
            f"{name}: {test['id']} {test['date']} {test['country']} "
            f"{test['mean_throughput_mbps']:.2f} Mbps, {len(rows)} snapshots, "
            f"last at {rows['t_us'].iloc[-1] / 1e6:.3f} s, "
            f"{test['retrans_3s']:.1%} retransmitted by then, "
            f"test lasted {test['final_elapsed_s']:.1f} s, "
            f"{test['final_bytes_acked'] / 1e6:.0f} MB"
        )


if __name__ == "__main__":
    main()
