"""``make extract``: pull ndt7 download tests from BigQuery, one day per query.

**Maintainer only, on the host.** It needs a Google account in M-Lab Discuss and
the ``bq`` CLI; agents, CI and reviewers never run it. Reviewers use the
committed Parquet, checked by ``make data``.

For each day from ``--start`` to ``--end`` (inclusive), it:

1. skips the day if ``data/raw/<day>.json`` already exists, so a re-run resumes;
2. dry-runs ``sql/extract.sql`` and stops if the scan is over ``--max-gb``;
3. runs it with ``--maximum_bytes_billed`` and writes ``data/raw/<day>.json``.

Every ``bq`` call is built by :func:`bq_query_command`, which always passes
``--project_id=measurement-lab``, ``--use_legacy_sql=false`` and
``--maximum_bytes_billed``, and never a destination table. Then it builds
``data/pathtrack_tests.parquet`` (one row per test) and
``data/pathtrack_snapshots.parquet`` (one row per snapshot in the first 3 s),
keeping M-Lab's units, and writes ``data/SHA256SUMS``.

Usage::

    python -m pathtrack.extract --start 2026-10-26 --end 2026-11-22 \\
        [--max-gb 60] [--per-day 4000]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from pathtrack.checksums import SUMS_NAME, write_sha256sums

PROJECT = "measurement-lab"
DEFAULT_MAX_GB = 60.0
DEFAULT_PER_DAY = 4000
GB = 1_000_000_000  # decimal GB, as BigQuery reports bytes processed

TESTS_FILE = "pathtrack_tests.parquet"
SNAPSHOTS_FILE = "pathtrack_snapshots.parquet"
PARQUET_WARN_MB = 50.0  # spec §3.6: above this, ship the data as a release asset

# Filters, repeated from sql/extract.sql (spec §3.4) to check every row.
FULL_LENGTH_US = (9_000_000, 15_500_000)
EARLY_EXIT_BYTES = 240_000_000
SNAPSHOT_CUT_US = 3_000_000

# Output columns, in order: (column, Arrow type). Names match the SQL aliases.
# Units are M-Lab's: µs for times and RTTs, ms for a_min_rtt_ms, bytes/s (Bps)
# for delivery_rate_Bps and bbr_bw_Bps.
TEST_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("id", pa.string()),
    ("date", pa.date32()),
    ("mean_throughput_mbps", pa.float64()),
    ("a_min_rtt_ms", pa.float64()),
    ("a_loss_rate", pa.float64()),
    ("asn", pa.int64()),
    ("country", pa.string()),
    ("n_meas", pa.int64()),
    ("n_snap_3s", pa.int64()),  # computed here: snapshots kept for this test
    ("final_elapsed_us", pa.int64()),
    ("final_bytes_acked", pa.int64()),
)
SNAPSHOT_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("id", pa.string()),
    ("t_us", pa.int64()),
    ("bytes_acked", pa.int64()),
    ("rtt_us", pa.int64()),
    ("rttvar_us", pa.int64()),
    ("minrtt_us", pa.int64()),
    ("snd_cwnd", pa.int64()),
    ("ca_state", pa.int64()),
    ("total_retrans", pa.int64()),
    ("bytes_retrans", pa.int64()),
    ("rwnd_limited_us", pa.int64()),
    ("sndbuf_limited_us", pa.int64()),
    ("busy_time_us", pa.int64()),
    ("delivery_rate_Bps", pa.int64()),
    ("bbr_bw_Bps", pa.int64()),
    ("bbr_minrtt_us", pa.int64()),
)
COMPUTED_TEST_COLUMNS = frozenset({"n_snap_3s"})


class ExtractError(Exception):
    """The extract can't continue; the message says why and what to do."""


@dataclass(frozen=True)
class DayResult:
    """Outcome for one day: bytes the dry run reported (``None`` if unknown),
    rows written, and whether the raw file already existed (resumed)."""

    day: date
    bytes_processed: int | None
    rows: int
    resumed: bool


# --- bq ----------------------------------------------------------------------


def bq_query_command(
    *, day: date, per_day: int, max_bytes: int, dry_run: bool
) -> list[str]:
    """Build the ``bq query`` argv for one day.

    Always includes ``--project_id=measurement-lab``, ``--use_legacy_sql=false``
    and ``--maximum_bytes_billed=<max_bytes>``; never a destination table. The
    SQL itself goes on stdin. ``max_bytes`` and ``per_day`` must be positive.
    """
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")
    if per_day <= 0:
        raise ValueError(f"per_day must be positive, got {per_day}")
    cmd = [
        "bq",
        f"--project_id={PROJECT}",
        "query",
        "--use_legacy_sql=false",
        f"--maximum_bytes_billed={max_bytes}",
        f"--parameter=day:DATE:{day.isoformat()}",
        f"--parameter=per_day:INT64:{per_day}",
        "--format=json",
    ]
    if dry_run:
        cmd.append("--dry_run")
    else:
        cmd.append(f"--max_rows={per_day}")
    return cmd


def _run_bq(cmd: list[str], sql: str) -> str:
    """Run a ``bq`` command with ``sql`` on stdin; return its stdout."""
    try:
        proc = subprocess.run(
            cmd, input=sql, capture_output=True, text=True, check=False
        )
    except FileNotFoundError as err:
        raise ExtractError(
            "bq not found. make extract runs on the maintainer's host, with the "
            "Google Cloud SDK installed and `gcloud auth login` done."
        ) from err
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ExtractError(f"bq exited with {proc.returncode}: {detail}")
    return proc.stdout


def _parse_json(text: str, what: str) -> Any:
    try:
        return json.loads(text) if text.strip() else []
    except json.JSONDecodeError as err:
        raise ExtractError(f"{what}: bq output isn't JSON: {text[:200]!r}") from err


def dry_run_bytes(sql: str, *, day: date, per_day: int, max_bytes: int) -> int:
    """Dry-run the query for ``day``; return the bytes it would scan."""
    cmd = bq_query_command(day=day, per_day=per_day, max_bytes=max_bytes, dry_run=True)
    job = _parse_json(_run_bq(cmd, sql), f"{day} dry run")
    try:
        return int(job["statistics"]["totalBytesProcessed"])
    except (KeyError, TypeError, ValueError) as err:
        raise ExtractError(f"{day} dry run: no totalBytesProcessed in {job}") from err


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def extract_day(
    sql: str, *, day: date, raw_dir: Path, per_day: int, max_bytes: int
) -> DayResult:
    """Pull one day into ``raw_dir/<day>.json``, or reuse it if present.

    Dry-runs first and raises :class:`ExtractError` if the scan would exceed
    ``max_bytes``; the real query runs with the same cap. The raw file is
    written last and atomically, so its presence means the day is complete.
    """
    raw_path = raw_dir / f"{day.isoformat()}.json"
    meta_path = raw_dir / f"{day.isoformat()}.meta.json"
    if raw_path.exists():
        rows = _parse_json(raw_path.read_text(encoding="utf-8"), str(raw_path))
        bytes_processed = None
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            bytes_processed = meta.get("bytes_processed")
            if meta.get("per_day") != per_day:
                print(
                    f"warning: {raw_path} was pulled with per_day="
                    f"{meta.get('per_day')}, not {per_day}; delete it to re-pull",
                    file=sys.stderr,
                )
        return DayResult(day, bytes_processed, len(rows), resumed=True)

    scanned = dry_run_bytes(sql, day=day, per_day=per_day, max_bytes=max_bytes)
    if scanned > max_bytes:
        raise ExtractError(
            f"{day}: the dry run would scan {scanned / GB:.1f} GB, over the "
            f"--max-gb limit of {max_bytes / GB:.1f} GB. Nothing was queried. "
            "Check the column list and date filter in sql/extract.sql, or rerun "
            "with a higher --max-gb if the size is expected."
        )

    cmd = bq_query_command(day=day, per_day=per_day, max_bytes=max_bytes, dry_run=False)
    stdout = _run_bq(cmd, sql)
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        rows = _parse_json(stdout, f"{day} query")
        if not isinstance(rows, list):
            raise ExtractError(f"{day} query: expected a JSON array of rows")
    except ExtractError:
        # The query was billed: keep its output to inspect, under a name that
        # doesn't count as a finished day.
        _write_atomic(raw_dir / f"{day.isoformat()}.json.unparsed", stdout)
        raise

    meta = {"day": day.isoformat(), "bytes_processed": scanned, "per_day": per_day}
    _write_atomic(meta_path, json.dumps(meta) + "\n")
    _write_atomic(raw_path, stdout)
    return DayResult(day, scanned, len(rows), resumed=False)


# --- Parquet -----------------------------------------------------------------


def _convert(value: Any, typ: pa.DataType, where: str) -> Any:
    """Convert one bq JSON value (a string, or null) to a Python value."""
    if value is None:
        return None
    try:
        if pa.types.is_int64(typ):
            return int(value)
        if pa.types.is_float64(typ):
            return float(value)
        if pa.types.is_date32(typ):
            return date.fromisoformat(value)
        return str(value)
    except ValueError as err:
        raise ExtractError(f"{where}: can't read {value!r} as {typ}") from err


def _check_test(test: dict[str, Any], snaps: list[dict[str, Any]]) -> None:
    """Raise if a row breaks the spec §3.4 filters the SQL should have applied."""
    tid = test["id"]
    target = test["mean_throughput_mbps"]
    if target is None or target <= 0:
        raise ExtractError(f"test {tid}: zero or missing mean_throughput_mbps")
    final_t, final_bytes = test["final_elapsed_us"], test["final_bytes_acked"]
    full_length = final_t is not None and (
        FULL_LENGTH_US[0] <= final_t <= FULL_LENGTH_US[1]
    )
    early_exit = final_bytes is not None and final_bytes >= EARLY_EXIT_BYTES
    if not (full_length or early_exit):
        raise ExtractError(
            f"test {tid}: neither full-length nor an early exit "
            f"(final_elapsed_us={final_t}, final_bytes_acked={final_bytes})"
        )
    times = [s["t_us"] for s in snaps]
    if any(t is None or t > SNAPSHOT_CUT_US for t in times):
        raise ExtractError(f"test {tid}: snapshot time missing or after 3 s")
    if times != sorted(times):
        raise ExtractError(f"test {tid}: snapshots aren't in time order")


def build_tables(raw_files: Sequence[Path]) -> tuple[pa.Table, pa.Table, int]:
    """Read per-day bq JSON files into the tests and snapshots tables.

    Each row is checked against the spec §3.4 filters (:class:`ExtractError` if
    one fails). A test ``id`` seen before is skipped. Tests are sorted by
    (date, id), and snapshots by (id order of the tests, t_us). Units are left
    as extracted. Returns ``(tests, snapshots, duplicates_skipped)``.
    """
    tests: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    for raw_path in raw_files:
        rows = _parse_json(raw_path.read_text(encoding="utf-8"), str(raw_path))
        for i, row in enumerate(rows):
            where = f"{raw_path.name} row {i}"
            try:
                test = {
                    name: _convert(row[name], typ, f"{where} {name}")
                    for name, typ in TEST_COLUMNS
                    if name not in COMPUTED_TEST_COLUMNS
                }
                snaps = [
                    {
                        name: (
                            test["id"]
                            if name == "id"
                            else _convert(s[name], typ, f"{where} {name}")
                        )
                        for name, typ in SNAPSHOT_COLUMNS
                    }
                    for s in row["first3s"] or []
                ]
            except KeyError as err:
                raise ExtractError(f"{where}: missing field {err}") from err
            if test["id"] is None:
                raise ExtractError(f"{where}: missing id")
            if test["id"] in seen:
                duplicates += 1
                continue
            seen.add(test["id"])
            _check_test(test, snaps)
            test["n_snap_3s"] = len(snaps)
            tests.append(test)
            snapshots.extend(snaps)

    tests.sort(key=lambda t: (t["date"], t["id"]))
    order = {t["id"]: i for i, t in enumerate(tests)}
    snapshots.sort(key=lambda s: (order[s["id"]], s["t_us"]))
    return (
        _to_table(tests, TEST_COLUMNS),
        _to_table(snapshots, SNAPSHOT_COLUMNS),
        duplicates,
    )


def _to_table(
    rows: list[dict[str, Any]], columns: tuple[tuple[str, pa.DataType], ...]
) -> pa.Table:
    schema = pa.schema([pa.field(name, typ) for name, typ in columns])
    return pa.Table.from_pylist(rows, schema=schema)


def write_outputs(tests: pa.Table, snapshots: pa.Table, data_dir: Path) -> None:
    """Write both Parquet files (zstd) to ``data_dir``, then ``SHA256SUMS``."""
    paths = []
    for table, name in ((tests, TESTS_FILE), (snapshots, SNAPSHOTS_FILE)):
        path = data_dir / name
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
        paths.append(path)
    write_sha256sums(paths, data_dir / SUMS_NAME)


# --- CLI ---------------------------------------------------------------------


def _days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def run(
    *,
    start: date,
    end: date,
    max_gb: float,
    per_day: int,
    sql_path: Path,
    data_dir: Path,
    out: Callable[[str], None] = print,
) -> None:
    """Pull every day from ``start`` to ``end``, then build the Parquet files."""
    if end < start:
        raise ExtractError(f"--end {end} is before --start {start}")
    if max_gb <= 0:
        raise ExtractError("--max-gb must be positive")
    if per_day <= 0:
        raise ExtractError("--per-day must be positive")
    sql = sql_path.read_text(encoding="utf-8")
    max_bytes = int(max_gb * GB)
    raw_dir = data_dir / "raw"

    results = []
    out(f"Project {PROJECT}; cap {max_gb:g} GB per day; {per_day} tests per day")
    for day in _days(start, end):
        result = extract_day(
            sql, day=day, raw_dir=raw_dir, per_day=per_day, max_bytes=max_bytes
        )
        results.append(result)
        scanned = (
            "? GB"
            if result.bytes_processed is None
            else f"{result.bytes_processed / GB:.1f} GB"
        )
        note = " (already pulled; skipped)" if result.resumed else ""
        short = f"  < {per_day}" if result.rows < per_day else ""
        out(f"{day}  scanned {scanned:>9}  rows {result.rows:>6}{short}{note}")

    queried = sum(r.bytes_processed or 0 for r in results if not r.resumed)
    total = sum(r.bytes_processed or 0 for r in results)
    out(
        f"Days {len(results)}  rows {sum(r.rows for r in results)}  "
        f"scanned {total / GB:.1f} GB in all, {queried / GB:.1f} GB in this run"
    )

    tests, snapshots, duplicates = build_tables(
        [raw_dir / f"{r.day.isoformat()}.json" for r in results]
    )
    write_outputs(tests, snapshots, data_dir)
    if duplicates:
        out(f"Skipped {duplicates} repeated test ids")
    out(f"Tests {tests.num_rows}  snapshots {snapshots.num_rows}")
    for name in (TESTS_FILE, SNAPSHOTS_FILE):
        size_mb = (data_dir / name).stat().st_size / 1e6
        warn = (
            f"  over {PARQUET_WARN_MB:g} MB: spec §3.6 says ship it as a release"
            if size_mb > PARQUET_WARN_MB
            else ""
        )
        out(f"Wrote {data_dir / name} ({size_mb:.1f} MB){warn}")
    out(f"Wrote {data_dir / SUMS_NAME}")


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point. Returns an exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m pathtrack.extract",
        description="Pull ndt7 download tests from BigQuery (maintainer only).",
    )
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--max-gb",
        type=float,
        default=DEFAULT_MAX_GB,
        help="stop if a day's dry run scans more than this (decimal GB)",
    )
    parser.add_argument("--per-day", type=int, default=DEFAULT_PER_DAY)
    parser.add_argument("--sql", type=Path, default=Path("sql/extract.sql"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    try:
        run(
            start=args.start,
            end=args.end,
            max_gb=args.max_gb,
            per_day=args.per_day,
            sql_path=args.sql,
            data_dir=args.data_dir,
        )
    except ExtractError as err:
        print(f"extract: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
