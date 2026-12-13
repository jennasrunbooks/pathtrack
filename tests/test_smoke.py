"""Smoke test: the package installs (editable, via `uv sync`) and imports."""

import re

import pathtrack


def test_version_is_a_release_string() -> None:
    assert isinstance(pathtrack.__version__, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+", pathtrack.__version__)
