"""The committed result CSV files and tables equal what the code regenerates from the records."""
import tempfile
from pathlib import Path

import pytest

from mirepro import export as E
from mirepro import tables as T

ROOT = Path(__file__).resolve().parents[1]


def test_results_csv_regenerate_identically():
    with tempfile.TemporaryDirectory() as tmp:
        for p in E.write_all(Path(tmp)):
            rel = p.relative_to(tmp)
            assert p.read_text(encoding="utf-8") == (ROOT / "results" / rel).read_text(encoding="utf-8"), rel


@pytest.mark.slow
def test_tables_regenerate_identically():
    with tempfile.TemporaryDirectory() as tmp:
        for p in T.write_all(Path(tmp)):
            assert p.read_text(encoding="utf-8") == (ROOT / "tables" / p.name).read_text(encoding="utf-8"), p.name
