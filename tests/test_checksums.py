"""Tests for data/SHA256SUMS writing and ``make data`` verification."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

from pathtrack import checksums

ROOT = Path(__file__).resolve().parents[1]


def _make_files(data_dir: Path) -> list[Path]:
    paths = []
    for name, body in (("b.parquet", b"snapshots"), ("a.parquet", b"tests")):
        path = data_dir / name
        path.write_bytes(body)
        paths.append(path)
    return paths


def test_written_sums_are_sha256sum_format(tmp_path: Path) -> None:
    text = checksums.write_sha256sums(_make_files(tmp_path), tmp_path / "SHA256SUMS")
    expected = "".join(
        f"{hashlib.sha256(body).hexdigest()}  {name}\n"
        for name, body in (("a.parquet", b"tests"), ("b.parquet", b"snapshots"))
    )
    assert text == expected
    assert (tmp_path / "SHA256SUMS").read_text(encoding="utf-8") == expected


def test_sha256sum_tool_accepts_the_file(tmp_path: Path) -> None:
    checksums.write_sha256sums(_make_files(tmp_path), tmp_path / "SHA256SUMS")
    result = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"], cwd=tmp_path, capture_output=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_verify_passes_on_untouched_files(tmp_path: Path) -> None:
    checksums.write_sha256sums(_make_files(tmp_path), tmp_path / "SHA256SUMS")
    assert checksums.verify_sha256sums(tmp_path) == []
    assert checksums.main([str(tmp_path)]) == 0


def test_verify_reports_a_changed_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checksums.write_sha256sums(_make_files(tmp_path), tmp_path / "SHA256SUMS")
    (tmp_path / "a.parquet").write_bytes(b"tampered")
    assert checksums.verify_sha256sums(tmp_path) == ["a.parquet: checksum mismatch"]
    assert checksums.main([str(tmp_path)]) == 1
    assert "FAIL a.parquet: checksum mismatch" in capsys.readouterr().err


def test_verify_reports_missing_and_unlisted_files(tmp_path: Path) -> None:
    files = _make_files(tmp_path)
    checksums.write_sha256sums(files[:1], tmp_path / "SHA256SUMS")  # b only
    files[0].unlink()
    (tmp_path / "c.parquet").write_bytes(b"new")
    assert checksums.verify_sha256sums(tmp_path) == [
        "b.parquet: listed in SHA256SUMS but missing",
        "a.parquet: not listed in SHA256SUMS",
        "c.parquet: not listed in SHA256SUMS",
    ]


def test_verify_without_sums_file_says_why(tmp_path: Path) -> None:
    [problem] = checksums.verify_sha256sums(tmp_path)
    assert "haven't been committed yet" in problem


@pytest.mark.parametrize(
    "text", ["not-a-digest  a.parquet\n", f"{'0' * 64} a.parquet\n", f"{'0' * 64}  \n"]
)
def test_malformed_sums_file_is_reported(tmp_path: Path, text: str) -> None:
    (tmp_path / "SHA256SUMS").write_text(text, encoding="utf-8")
    [problem] = checksums.verify_sha256sums(tmp_path)
    assert "malformed" in problem


def test_files_outside_the_sums_directory_are_refused(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    with pytest.raises(ValueError, match="isn't in"):
        checksums.write_sha256sums(
            _make_files(tmp_path), tmp_path / "sub" / "SHA256SUMS"
        )


def test_make_data_runs_the_verifier() -> None:
    result = subprocess.run(
        ["make", "-n", "data"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert "python -m pathtrack.checksums data" in result.stdout
