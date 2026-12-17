"""Rebuild ``tests/fixtures/mini/`` from the committed Parquet (run once, by hand).

    uv run --group train python tests/fixtures/build_mini.py

Copies a few real tests (M-Lab NDT, CC0; see data/ATTRIBUTION.md), picked for
their edge cases, into the same two Parquet files as ``data/``, and writes each
test's snapshots again as ndt7 server measurements (``ndt7.json``), the JSON
shape ``/predict`` receives. The ndt7 mapping below is written out here on
purpose, separately from ``pathtrack.data.NDT7_TO_RAW``, so the parity test
checks that mapping instead of repeating it.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "mini"

IDS = {
    "ndt-virtual-s8x5z_1791393634_0000000000223BE0": "no ASN",
    "ndt-bkfrp_1791492629_00000000001EB18F": "no ASN and no country",
    "ndt-nql67_1791477899_00000000002AC149": "no country; 1 snapshot by 1 s",
    "ndt-w6dvx_1791393953_00000000001AB3BA": "early exit over by 1 s",
    "ndt-47zlm_1791441386_00000000001395CB": "early exit over between 2 and 3 s",
    "ndt-255xv_1791355924_00000000001F1652": "1 snapshot by 1 s",
    "ndt-2cvl2_1791553509_0000000000118FFF": "reaches CA state Loss (4)",
    "ndt-2542p_1791540735_000000000011029F": "zero bytes_acked and zero BBR BW",
    "ndt-ls4g6_1791351112_00000000003C7239": "MinRTT sentinel (2^32 - 1 us) by 1 s",
}
EXTRA_DATES = ["2026-11-10", "2026-11-20"]  # one validation and one test-week test


def ndt7_measurement(row: pd.Series) -> dict:
    t = int(row.t_us)
    return {
        "Origin": "server",
        "Test": "download",
        "ConnectionInfo": {"Client": "192.0.2.1:50000", "Server": "198.51.100.1:443"},
        "BBRInfo": {
            "BW": int(row.bbr_bw_Bps),
            "MinRTT": int(row.bbr_minrtt_us),
            "PacingGain": 256,
            "CwndGain": 512,
            "ElapsedTime": t,
        },
        "TCPInfo": {
            "State": 1,
            "CAState": int(row.ca_state),
            "RTT": int(row.rtt_us),
            "RTTVar": int(row.rttvar_us),
            "MinRTT": int(row.minrtt_us),
            "SndCwnd": int(row.snd_cwnd),
            "TotalRetrans": int(row.total_retrans),
            "BytesRetrans": int(row.bytes_retrans),
            "BytesAcked": int(row.bytes_acked),
            "RWndLimited": int(row.rwnd_limited_us),
            "SndBufLimited": int(row.sndbuf_limited_us),
            "BusyTime": int(row.busy_time_us),
            "DeliveryRate": int(row.delivery_rate_Bps),
            "ElapsedTime": t,
        },
    }


def main() -> None:
    tests = pd.read_parquet(ROOT / "data" / "pathtrack_tests.parquet")
    snaps = pd.read_parquet(ROOT / "data" / "pathtrack_snapshots.parquet")
    ids = list(IDS)
    for d in EXTRA_DATES:
        day = tests[tests["date"].astype(str) == d]
        ids.append(str(day.loc[day["n_snap_3s"] >= 8, "id"].to_numpy()[0]))
    t = tests[tests["id"].isin(ids)].reset_index(drop=True)
    s = snaps[snaps["id"].isin(ids)].reset_index(drop=True)
    OUT.mkdir(exist_ok=True)
    t.to_parquet(OUT / "pathtrack_tests.parquet", index=False)
    s.to_parquet(OUT / "pathtrack_snapshots.parquet", index=False)
    payload = {}
    for tid, group in s.groupby("id", sort=True):
        ms: list[dict] = [{"AppInfo": {"NumBytes": 0, "ElapsedTime": 0}}]
        # Newest first, so the loader has to sort by time itself.
        ms += [ndt7_measurement(r) for _, r in group.iloc[::-1].iterrows()]
        payload[str(tid)] = ms
    (OUT / "ndt7.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(f"{len(t)} tests, {len(s)} snapshots -> {OUT}")


if __name__ == "__main__":
    main()
