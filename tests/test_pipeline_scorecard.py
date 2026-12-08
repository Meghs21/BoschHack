"""End-to-end scorecard logic (evaluation/evaluate_pipeline.py) on hand-made failures, alerts and incidents."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from evaluation.evaluate_pipeline import funnel

T0 = datetime(2005, 11, 10, tzinfo=timezone.utc)
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
H = timedelta(hours=1)


def _moment(rack, start, minutes=10):
    return {"start": start, "last_start": start, "episodes": [(rack, start, start + timedelta(minutes=minutes))]}


@pytest.fixture
def case():
    # m1: R1 at T0, alert 20 min BEFORE, incident INC-1 (High) decided 15 min before  -> early, full funnel
    # m2: R2 at T0+5h, alert 3 min after, but no incident on R2                     -> lost between Agent 2 and 3
    # m3: R3 at T0+10h, no alert, no incident                                        -> never detected
    # m4: R4 at T0+15h, alert on R5 only (wrong rack)                                -> not detected
    moms = [_moment("R1", T0), _moment("R2", T0 + 5 * H), _moment("R3", T0 + 10 * H), _moment("R4", T0 + 15 * H)]
    al = pl.DataFrame({"rack": ["R1", "R2", "R5"],
                       "alert_time": [T0 - timedelta(minutes=20), T0 + 5 * H + timedelta(minutes=3), T0 + 15 * H]})
    incs = [{"incident_id": "INC-1", "racks": ["R1"], "start": iso(T0 - timedelta(minutes=20)), "end": iso(T0 + 30 * timedelta(minutes=1))},
            {"incident_id": "INC-2", "racks": ["R5"], "start": iso(T0 + 15 * H), "end": iso(T0 + 15 * H + timedelta(minutes=5))}]
    risk = {"INC-1": {"risk": "High", "decided_at": iso(T0 - timedelta(minutes=15))},
            "INC-2": {"risk": "Low", "decided_at": iso(T0 + 15 * H + timedelta(minutes=5))}}
    return moms, al, incs, risk


def test_funnel_hand_computed(case):
    f = funnel(*case)
    assert f["failure_moments"] == 4
    assert f["funnel"] == {"detected_by_agent2": 0.5, "inside_an_incident": 0.25, "incident_rated_high": 0.25,
                           "incident_rated_med_or_high": 0.25, "incident_med_or_high_by_its_end": 0.25,
                           "lost_between_agent2_and_agent3": 0.25, "never_detected": 0.5}
    r = f["_rows"]
    assert r[0]["first_alert_min"] == -20.0 and r[0]["decision_min"] == -15.0 and r[0]["incident_id"] == "INC-1"
    assert r[1]["first_alert_min"] == 3.0 and r[1]["incident_id"] is None


def test_wrong_rack_never_counts(case):
    r = funnel(*case)["_rows"][3]
    assert not r["detected"] and not r["in_incident"]


def test_alert_window_boundaries():
    """Alert counts from 60 min before the start until the end + 5 min; one second outside does not."""
    m = [_moment("R1", T0, minutes=10)]
    inside = [T0 - H, T0 + timedelta(minutes=15)]
    outside = [T0 - H - timedelta(seconds=1), T0 + timedelta(minutes=15, seconds=1)]
    for t, want in [(x, True) for x in inside] + [(x, False) for x in outside]:
        f = funnel(m, pl.DataFrame({"rack": ["R1"], "alert_time": [t]}), [], {})
        assert f["_rows"][0]["detected"] is want, t


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data/outputs/pipeline_scorecard.json").exists(), reason="scorecard not built")
def test_real_scorecard_consistent_with_stage_scorecards():
    p = json.loads((ROOT / "data/outputs/pipeline_scorecard.json").read_text())
    strict = json.loads((ROOT / "data/outputs/scorecard_strict.json").read_text())
    assert p["failure_moments"] == strict["failure_moments_test"]                        # same failures as the slides
    assert p["funnel"]["detected_by_agent2"] == strict["agent2_a2-0.5_all"]["detected"]   # same detection rule
    assert p["period"][1].startswith("2005-12-21")                                        # hold-out sealed
    f = p["funnel"]
    assert f["incident_rated_high"] <= f["incident_rated_med_or_high"] <= f["inside_an_incident"]
    if "replay" in p:
        assert p["replay"]["flag_mismatches"] == 0
