"""Agent 1 hand-off on the REAL BGL data: template mining must not split register dumps. Skipped if absent."""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from agents.correlator.correlate import is_dump

DATA = Path(__file__).resolve().parents[1] / "data/processed"
pytestmark = pytest.mark.skipif(not (DATA / "templates.parquet").exists(), reason="real hand-off not built")


def test_templates_not_over_split():
    t = pl.read_parquet(DATA / "templates.parquet")
    dumps = t.filter(pl.col("template").map_elements(is_dump, return_dtype=pl.Boolean))
    assert t.height <= 450, t.height                 # was 935 before the dump masks, 385 after
    assert dumps.height <= 10, dumps["template"].to_list()


def test_every_line_has_a_known_template():
    t = set(pl.read_parquet(DATA / "templates.parquet")["template_id"])
    ids = pl.scan_parquet(DATA / "logs.parquet").filter(pl.col("parse_ok")).select(pl.col("template_id").unique()).collect()
    assert set(ids["template_id"]) == t and None not in t
