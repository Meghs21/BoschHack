"""The sealed hold-out (evaluation/periods.py) must never be scored by development scripts."""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from evaluation.periods import HOLDOUT_START, dev_end

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/outputs"
ALLOWED = {"periods.py", "score_holdout.py", "test_holdout.py"}


def test_dev_end_caps_at_holdout():
    late = HOLDOUT_START + timedelta(days=9)
    assert dev_end(late) == HOLDOUT_START
    assert dev_end(late.replace(tzinfo=None)) == HOLDOUT_START          # naive input treated as UTC
    early = HOLDOUT_START - timedelta(days=1)
    assert dev_end(early) == early


def test_only_the_sealed_scorer_names_the_holdout():
    """Everything else must go through dev_end()/split_time(), never read HOLDOUT_START directly."""
    for f in ROOT.rglob("*.py"):
        if f.name in ALLOWED or ".venv" in f.parts:
            continue
        assert "HOLDOUT_START" not in f.read_text(encoding="utf-8", errors="ignore"), f


def test_evaluation_scripts_do_not_score_to_data_end():
    """The old pattern 'score until the last timestamp' must not come back."""
    for f in (ROOT / "evaluation").glob("*.py"):
        if f.name in ALLOWED:
            continue
        assert not re.search(r"t1\s*\+\s*span", f.read_text(encoding="utf-8")), f


def test_evaluate_windows_respects_end():
    from evaluation.evaluate import evaluate_windows
    t = [HOLDOUT_START - timedelta(minutes=10), HOLDOUT_START - timedelta(minutes=5), HOLDOUT_START, HOLDOUT_START + timedelta(minutes=5)]
    scored = pl.DataFrame({"rack": ["R1"] * 4, "ts": t, "total": [1] * 4, "flag": [True] * 4})
    labels = pl.DataFrame({"rack": ["R1"] * 4, "ts": t, "alerts": [1, 0, 1, 1]})
    r = evaluate_windows(scored, labels, t[0], {"a": pl.col("flag")}, end=HOLDOUT_START)
    assert r["test_windows"] == 2 and r["anomalous_windows"] == 1


@pytest.mark.skipif(not (ROOT / "data/processed/windows_5m_rack.parquet").exists(), reason="real data absent")
def test_split_time_stops_at_holdout():
    from evaluation.early_warnings import split_time
    split, end = split_time()
    assert split < end == HOLDOUT_START


@pytest.mark.skipif(not (OUT / "scorecard_strict.json").exists() or not (ROOT / "data/processed/windows_5m_rack.parquet").exists(), reason="outputs or data/processed absent")
def test_saved_dev_scorecards_exclude_holdout():
    s = json.loads((OUT / "scorecard_strict.json").read_text())
    assert datetime.fromisoformat(s["period"][1]) == HOLDOUT_START
    incs = json.loads((OUT / "incidents.json").read_text(encoding="utf-8"))
    from evaluation.early_warnings import split_time
    split, end = (x.strftime("%Y-%m-%dT%H:%M:%SZ") for x in split_time())
    n_dev = sum(split <= x["start"] < end for x in incs)
    assert json.loads((OUT / "incident_scorecard.json").read_text())["test_with_chosen_gap"]["incidents"] == n_dev


def test_holdout_opened_at_most_once():
    log = OUT / "holdout_log.json"
    if log.exists():
        assert len(json.loads(log.read_text(encoding="utf-8"))) == 1, "hold-out opened more than once: report it"


def test_sealed_scorer_refuses_second_opening(tmp_path, monkeypatch):
    from evaluation import score_holdout
    log = tmp_path / "holdout_log.json"
    log.write_text(json.dumps([{"when": "2026-01-01T00:00:00+00:00"}]))
    monkeypatch.setattr(score_holdout, "LOG", log)
    monkeypatch.setattr(score_holdout, "score_all", lambda: pytest.fail("must not score"))
    monkeypatch.setattr(sys, "argv", ["score_holdout", "--final", "test"])
    with pytest.raises(SystemExit, match="already opened"):
        score_holdout.main()


def test_sealed_scorer_needs_a_reason(monkeypatch):
    from evaluation import score_holdout
    monkeypatch.setattr(sys, "argv", ["score_holdout"])
    with pytest.raises(SystemExit):
        score_holdout.main()
