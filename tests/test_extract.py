"""Tests for ``make extract`` (src/pathtrack/extract.py) and sql/extract.sql.

No network and no BigQuery: ``subprocess.run`` is replaced by a fake that
returns the fixtures in tests/fixtures/ and records every command.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pathtrack import extract
from pathtrack.checksums import verify_sha256sums

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
SQL_PATH = ROOT / "sql" / "extract.sql"
DAY_JSON = (FIXTURES / "bq_day.json").read_text(encoding="utf-8")
DRY_RUN_JSON = (FIXTURES / "bq_dry_run.json").read_text(encoding="utf-8")
DRY_RUN_BYTES = 39_800_000_000


class FakeBq:
    """Stands in for ``subprocess.run``; records each argv and its stdin."""

    def __init__(self, dry_run_json: str = DRY_RUN_JSON, rows_json: str = DAY_JSON):
        self.calls: list[list[str]] = []
        self.inputs: list[str] = []
        self.dry_run_json = dry_run_json
        self.rows_json = rows_json

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append(list(cmd))
        self.inputs.append(kwargs.get("input", ""))
        stdout = self.dry_run_json if "--dry_run" in cmd else self.rows_json
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")


@pytest.fixture
def fake_bq(monkeypatch: pytest.MonkeyPatch) -> FakeBq:
    fake = FakeBq()
    monkeypatch.setattr(extract.subprocess, "run", fake)
    return fake


def _run(data_dir: Path, start: str, end: str, max_gb: float = 60.0) -> list[str]:
    lines: list[str] = []
    extract.run(
        start=date.fromisoformat(start),
        end=date.fromisoformat(end),
        max_gb=max_gb,
        per_day=4000,
        sql_path=SQL_PATH,
        data_dir=data_dir,
        out=lines.append,
    )
    return lines


def _sql_without_comments() -> str:
    return re.sub(r"--[^\n]*", "", SQL_PATH.read_text(encoding="utf-8"))


# --- bq commands ---------------------------------------------------------------


@pytest.mark.parametrize("dry_run", [True, False])
def test_built_command_has_project_dialect_and_byte_cap(dry_run: bool) -> None:
    cmd = extract.bq_query_command(
        day=date(2026, 10, 26), per_day=4000, max_bytes=60 * 10**9, dry_run=dry_run
    )
    assert cmd[:3] == ["bq", "--project_id=measurement-lab", "query"]
    assert "--use_legacy_sql=false" in cmd
    assert "--maximum_bytes_billed=60000000000" in cmd
    assert "--parameter=day:DATE:2026-10-26" in cmd
    assert "--parameter=per_day:INT64:4000" in cmd
    assert ("--dry_run" in cmd) is dry_run
    # bq prints only 100 rows unless told otherwise.
    assert ("--max_rows=4000" in cmd) is not dry_run
    assert not any("destination" in arg for arg in cmd)


@pytest.mark.parametrize(("max_bytes", "per_day"), [(0, 4000), (-1, 4000), (10**9, 0)])
def test_built_command_refuses_a_missing_cap_or_sample(
    max_bytes: int, per_day: int
) -> None:
    with pytest.raises(ValueError):
        extract.bq_query_command(
            day=date(2026, 10, 26), per_day=per_day, max_bytes=max_bytes, dry_run=True
        )


def test_every_bq_call_in_a_run_is_capped(fake_bq: FakeBq, tmp_path: Path) -> None:
    _run(tmp_path, "2026-10-26", "2026-10-27")
    assert len(fake_bq.calls) == 4  # dry run + query, for each of 2 days
    for cmd in fake_bq.calls:
        assert cmd[0] == "bq"
        assert "--project_id=measurement-lab" in cmd
        assert "--use_legacy_sql=false" in cmd
        assert "--maximum_bytes_billed=60000000000" in cmd
        assert not any("destination" in arg for arg in cmd)
    # Dry run first, then the real query, for each day.
    assert ["--dry_run" in cmd for cmd in fake_bq.calls] == [True, False, True, False]
    assert fake_bq.inputs[0] == SQL_PATH.read_text(encoding="utf-8")


def test_over_limit_dry_run_stops_before_querying(
    fake_bq: FakeBq, tmp_path: Path
) -> None:
    with pytest.raises(extract.ExtractError, match="over the --max-gb limit"):
        _run(tmp_path, "2026-10-26", "2026-10-27", max_gb=30.0)
    assert len(fake_bq.calls) == 1 and "--dry_run" in fake_bq.calls[0]
    assert not (tmp_path / "raw" / "2026-10-26.json").exists()
    assert not (tmp_path / extract.TESTS_FILE).exists()


def test_cli_reports_the_over_limit_stop(
    fake_bq: FakeBq, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = extract.main(
        [
            "--start=2026-10-26",
            "--end=2026-10-26",
            "--max-gb=30",
            f"--sql={SQL_PATH}",
            f"--data-dir={tmp_path}",
        ]
    )
    assert code == 1
    assert "39.8 GB, over the --max-gb limit of 30.0 GB" in capsys.readouterr().err


def test_rerun_skips_days_already_pulled(fake_bq: FakeBq, tmp_path: Path) -> None:
    _run(tmp_path, "2026-10-26", "2026-10-26")
    assert len(fake_bq.calls) == 2
    fake_bq.calls.clear()

    lines = _run(tmp_path, "2026-10-26", "2026-10-27")
    # Only the new day is queried; the first day comes from data/raw/.
    assert all("--parameter=day:DATE:2026-10-27" in cmd for cmd in fake_bq.calls)
    assert len(fake_bq.calls) == 2
    assert any("2026-10-26" in line and "skipped" in line for line in lines)
    assert any("scanned 79.6 GB in all, 39.8 GB in this run" in line for line in lines)


def test_failed_query_leaves_no_raw_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def failing(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if "--dry_run" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=DRY_RUN_JSON, stderr="")
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="Access Denied")

    monkeypatch.setattr(extract.subprocess, "run", failing)
    with pytest.raises(extract.ExtractError, match="Access Denied"):
        _run(tmp_path, "2026-10-26", "2026-10-26")
    assert not (tmp_path / "raw" / "2026-10-26.json").exists()


def test_unparsable_output_is_kept_but_not_resumed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = FakeBq(rows_json="Waiting on bqjob_1 ... (0s)\n[]")
    monkeypatch.setattr(extract.subprocess, "run", fake)
    with pytest.raises(extract.ExtractError, match="isn't JSON"):
        _run(tmp_path, "2026-10-26", "2026-10-26")
    assert (tmp_path / "raw" / "2026-10-26.json.unparsed").exists()
    assert not (tmp_path / "raw" / "2026-10-26.json").exists()


# --- Parquet and checksums ------------------------------------------------------


def test_builds_parquet_with_raw_units_and_checksums(
    fake_bq: FakeBq, tmp_path: Path
) -> None:
    lines = _run(tmp_path, "2026-10-26", "2026-10-26")
    tests = pq.read_table(tmp_path / extract.TESTS_FILE)
    snaps = pq.read_table(tmp_path / extract.SNAPSHOTS_FILE)

    assert tests.schema == pa.schema(extract.TEST_COLUMNS)
    assert snaps.schema == pa.schema(extract.SNAPSHOT_COLUMNS)
    assert tests.column("id").to_pylist() == [
        "ndt-fake_0001",
        "ndt-fake_0002",
        "ndt-fake_0003",
    ]
    assert tests.column("n_snap_3s").to_pylist() == [2, 0, 3]
    assert snaps.num_rows == 5
    assert (
        snaps.column("id").to_pylist() == ["ndt-fake_0001"] * 2 + ["ndt-fake_0003"] * 3
    )

    first = tests.slice(0, 1).to_pylist()[0]
    assert first["date"] == date(2026, 10, 26)
    assert first["mean_throughput_mbps"] == 333.3
    assert first["asn"] is None and first["country"] is None
    assert first["final_bytes_acked"] == 250_000_000
    # Units are M-Lab's, untouched: µs and bytes/s.
    snap = snaps.slice(0, 1).to_pylist()[0]
    assert snap["t_us"] == 98_000
    assert snap["bbr_bw_Bps"] is None
    assert snaps.slice(1, 1).to_pylist()[0]["bbr_bw_Bps"] == 41_000_000

    assert verify_sha256sums(tmp_path) == []
    assert any("Tests 3  snapshots 5" in line for line in lines)


def test_repeated_test_ids_are_kept_once(fake_bq: FakeBq, tmp_path: Path) -> None:
    lines = _run(tmp_path, "2026-10-26", "2026-10-27")  # same fixture both days
    tests = pq.read_table(tmp_path / extract.TESTS_FILE)
    assert tests.num_rows == 3
    assert pq.read_table(tmp_path / extract.SNAPSHOTS_FILE).num_rows == 5
    assert any("Skipped 3 repeated test ids" in line for line in lines)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("mean_throughput_mbps", "0.0", "zero or missing"),
        ("mean_throughput_mbps", None, "zero or missing"),
        ("final_elapsed_us", "4500000", "neither full-length nor an early exit"),
        ("final_elapsed_us", "15600000", "neither full-length nor an early exit"),
        ("asn", "AS7922", "can't read"),
    ],
)
def test_rows_breaking_the_filters_stop_the_build(
    tmp_path: Path, field: str, value: str | None, message: str
) -> None:
    rows = json.loads(DAY_JSON)
    rows[0][field] = value
    raw = tmp_path / "2026-10-26.json"
    raw.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(extract.ExtractError, match=message):
        extract.build_tables([raw])


def test_snapshots_after_3_s_stop_the_build(tmp_path: Path) -> None:
    rows = json.loads(DAY_JSON)
    rows[0]["first3s"][-1]["t_us"] = "3000001"
    raw = tmp_path / "2026-10-26.json"
    raw.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(extract.ExtractError, match="after 3 s"):
        extract.build_tables([raw])


# --- SQL -------------------------------------------------------------------------


def test_sql_reads_only_leaf_columns_of_raw() -> None:
    sql = _sql_without_comments()
    raw_refs = set(re.findall(r"\braw(?:\.\w+)*", sql))
    # The array is only ever unnested; each field is then read as a leaf (m.X.Y).
    assert raw_refs == {"raw.Download.ServerMeasurements"}
    assert sql.count("UNNEST(raw.Download.ServerMeasurements) AS m") == sql.count(
        "raw.Download.ServerMeasurements"
    )
    assert not re.search(r"\bm\b(?!\.)", sql.replace("AS m\n", "\n"))
    assert not re.search(r"SELECT\s+\*", sql)


def test_sql_filters_the_date_partition_by_parameter() -> None:
    sql = _sql_without_comments()
    assert re.search(r"WHERE\s+date\s*=\s*@day\b", sql)
    assert "FROM `measurement-lab.ndt.ndt7`" in sql
    assert re.search(r"ORDER BY FARM_FINGERPRINT\(id\), id\s+LIMIT @per_day", sql)
    assert "m.TCPInfo.ElapsedTime <= 3000000" in sql


def test_sql_aliases_match_the_parquet_columns() -> None:
    sql = _sql_without_comments()
    aliases = set(re.findall(r"\bAS (\w+)", sql))
    plain = {"id", "date", "mean_throughput_mbps", "a_min_rtt_ms", "a_loss_rate"}
    for name, _ in extract.TEST_COLUMNS:
        if name not in extract.COMPUTED_TEST_COLUMNS:
            assert name in aliases | plain, name
    for name, _ in extract.SNAPSHOT_COLUMNS:
        if name != "id":
            assert name in aliases, name
