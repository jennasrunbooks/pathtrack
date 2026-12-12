"""PathTrack feasibility checks on the 1k-test sample pulled by scripts/feasibility.sh.

Usage: uv run python scripts/feasibility_check.py data/sample_1k.json
Prints the snapshot cadence, data quality, a first look at the baseline, and GO / NO-GO.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QUOTA_BYTES = 10 * 2**40  # M-Lab: 10 TiB per user per day
DAYS_PLANNED = 14


def num(x):
    return None if x is None else float(x)


def load(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = json.loads(path.read_text())
    tests, snaps = [], []
    for r in rows:
        tests.append({
            "id": r["id"],
            "mbps": num(r["MeanThroughputMbps"]),
            "minrtt_ms": num(r["MinRTT"]),
            "loss": num(r["LossRate"]),
            "asn": r.get("asn"),
            "country": r.get("country"),
            "n_meas": num(r["n_meas"]),
            "dur_s": (num(r["dur_us"]) or 0) / 1e6,
        })
        for s in r.get("first3s") or []:
            snaps.append({"id": r["id"], **{k: num(v) for k, v in s.items()}})
    return pd.DataFrame(tests), pd.DataFrame(snaps)


def throughput_so_far(snaps: pd.DataFrame, t_s: float) -> pd.Series:
    """Mbps from the last snapshot at or before t_s: the no-ML baseline."""
    s = snaps[snaps.t_us <= t_s * 1e6].sort_values("t_us").groupby("id").last()
    return 8 * s.bytes_acked / s.t_us


def main(path: Path) -> None:
    tests, snaps = load(path)
    print(f"Tests: {len(tests)}   snapshots in first 3 s: {len(snaps)}\n")

    # 1. Cadence
    gaps_ms = snaps.sort_values(["id", "t_us"]).groupby("id").t_us.diff().dropna() / 1e3
    before_1s = snaps[snaps.t_us <= 1e6].groupby("id").size().reindex(tests.id, fill_value=0)
    print("1. Cadence")
    print(f"   measurements per test (median): {tests.n_meas.median():.0f}   (expect ~40)")
    print(f"   gap between snapshots: median {gaps_ms.median():.0f} ms, "
          f"p10 {gaps_ms.quantile(.1):.0f}, p90 {gaps_ms.quantile(.9):.0f}   (expect ~250)")
    print(f"   snapshots before 1 s: median {before_1s.median():.0f}; "
          f"share of tests with >=3: {(before_1s >= 3).mean():.0%}")

    # 2. Full-length tests (drops early_exit and aborted tests)
    full = tests.dur_s.between(9.0, 15.5)
    print("\n2. Test length")
    print(f"   duration: median {tests.dur_s.median():.1f} s; full-length (9-15.5 s): {full.mean():.0%}")

    # 3. Data quality
    print("\n3. Data quality")
    print(f"   BBR BW present: {snaps.bbr_bw_Bps.notna().mean():.0%} of snapshots")
    print(f"   ASN present: {tests.asn.notna().mean():.0%}   country present: {tests.country.notna().mean():.0%}")
    print(f"   zero / missing final Mbps: {((tests.mbps <= 0) | tests.mbps.isna()).mean():.1%}")
    q = tests.mbps.quantile([.1, .5, .9, .99])
    print(f"   final Mbps p10/p50/p90/p99: {q.iloc[0]:.1f} / {q.iloc[1]:.1f} / {q.iloc[2]:.1f} / {q.iloc[3]:.1f}")

    # 4. Baseline: "throughput so far at T" vs the final label, full-length tests only
    print("\n4. Baseline 'throughput so far' (full-length tests)")
    final = tests[full].set_index("id").mbps
    for t in (1, 2, 3):
        pred = throughput_so_far(snaps, t).reindex(final.index).dropna()
        rel = ((pred - final.loc[pred.index]).abs() / final.loc[pred.index]).replace(np.inf, np.nan).dropna()
        print(f"   T={t}s: median relative error {rel.median():.0%} on {len(rel)} tests")
    print("   (High error at T=1 s is good news: it's the gap the model has to close.)")

    # 5. Cost extrapolation
    bytes_file = path.with_name(path.stem + ".bytes.txt")
    print("\n5. Cost")
    if bytes_file.exists():
        gb = float(bytes_file.read_text().split()[0])
        total = gb * 1e9 * DAYS_PLANNED
        print(f"   one day: {gb:.1f} GB scanned; {DAYS_PLANNED} days: {total/1e9:.0f} GB "
              f"= {total/QUOTA_BYTES:.1%} of one day's quota (M-Lab pays; your cost $0)")
        cost_ok = total < 0.5 * QUOTA_BYTES
    else:
        print("   no .bytes.txt next to the sample; skipped")
        cost_ok = True

    go = (before_1s >= 3).mean() >= 0.5 and full.mean() >= 0.5 and len(snaps) > 0 and cost_ok
    print(f"\n{'GO' if go else 'NO-GO'}: "
          + ("time series is usable at T=1 s; start sql/extract.sql"
             if go else "check the failing line above; fallback is Section 2.10"))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample_1k.json"))
