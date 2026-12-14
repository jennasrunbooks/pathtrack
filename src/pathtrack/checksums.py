"""Write and verify ``data/SHA256SUMS`` for the committed Parquet files.

Standard library only, so ``make data`` works after a plain ``uv sync`` (no
``train`` group). The file format is the one ``sha256sum`` writes and
``sha256sum -c`` reads: ``<64 hex digits><two spaces><file name>`` per line, with
names relative to the directory holding ``SHA256SUMS``.

Run as ``python -m pathtrack.checksums [DATA_DIR]`` (what ``make data`` does).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

SUMS_NAME = "SHA256SUMS"
_CHUNK_BYTES = 1 << 20


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of the file at ``path`` as 64 lowercase hex digits."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256sums(files: Iterable[Path], sums_path: Path) -> str:
    """Write a checksum line for each of ``files`` to ``sums_path``.

    Every file must sit directly in ``sums_path``'s directory. Lines are sorted
    by file name so the output is stable. Returns the text written.
    """
    lines = []
    for path in sorted(files, key=lambda p: p.name):
        if path.resolve().parent != sums_path.resolve().parent:
            raise ValueError(f"{path} isn't in {sums_path.parent}")
        lines.append(f"{sha256_file(path)}  {path.name}\n")
    text = "".join(lines)
    sums_path.write_text(text, encoding="utf-8")
    return text


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``SHA256SUMS`` text into ``{file name: hex digest}``.

    Raises ``ValueError`` on a malformed line or a repeated name.
    """
    entries: dict[str, str] = {}
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        digest, sep, name = line.partition("  ")
        name = name.removeprefix("*")
        valid_digest = len(digest) == 64 and all(
            c in "0123456789abcdef" for c in digest
        )
        if not sep or not name or not valid_digest:
            raise ValueError(f"line {n} is malformed: {line!r}")
        if name in entries:
            raise ValueError(f"line {n} repeats {name}")
        entries[name] = digest
    return entries


def verify_sha256sums(data_dir: Path) -> list[str]:
    """Check ``data_dir/SHA256SUMS`` against the files beside it.

    Also requires every ``*.parquet`` file in ``data_dir`` to be listed, so a
    regenerated file can't slip in without its checksum. Returns a list of
    problems; an empty list means every file matches.
    """
    sums_path = data_dir / SUMS_NAME
    if not sums_path.is_file():
        return [
            f"{sums_path} not found: the extract's Parquet files and checksums "
            "haven't been committed yet (plan line 4)"
        ]
    try:
        entries = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    except ValueError as err:
        return [f"{sums_path}: {err}"]
    if not entries:
        return [f"{sums_path} lists no files"]

    problems = []
    for name, expected in entries.items():
        path = data_dir / name
        if not path.is_file():
            problems.append(f"{name}: listed in {SUMS_NAME} but missing")
        elif sha256_file(path) != expected:
            problems.append(f"{name}: checksum mismatch")
    for path in sorted(data_dir.glob("*.parquet")):
        if path.name not in entries:
            problems.append(f"{path.name}: not listed in {SUMS_NAME}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Verify a data directory; print one line per file. Returns an exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m pathtrack.checksums",
        description=f"Verify DATA_DIR/{SUMS_NAME} against the files beside it.",
    )
    parser.add_argument("data_dir", nargs="?", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    data_dir: Path = args.data_dir

    problems = verify_sha256sums(data_dir)
    if problems:
        for problem in problems:
            print(f"FAIL {problem}", file=sys.stderr)
        return 1
    entries = parse_sha256sums((data_dir / SUMS_NAME).read_text(encoding="utf-8"))
    for name in entries:
        size_mb = (data_dir / name).stat().st_size / 1e6
        print(f"OK   {name} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
