"""Dashboard data layer: replay never shows the future, Low is never hidden, no labels reach the operator views."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from dashboard import data as D

ROOT = Path(__file__).resolve().parents[1]
OUT, PROCESSED = ROOT / "data" / "outputs", ROOT / "data" / "processed"
T0 = datetime(2005, 11, 18, 13, 30, tzinfo=timezone.utc)
iso = lambda m: (T0 + timedelta(minutes=m)).isoformat()


def world():
    inc = {"INC-1": {"incident_id": "INC-1", "start": iso(0), "end": iso(60), "n_racks": 64, "timeline": []},
           "INC-2": {"incident_id": "INC-2", "start": iso(-120), "end": iso(-100), "n_racks": 1, "timeline": []}}
    risk = {"INC-1": {"incident_id": "INC-1", "decided_at": iso(5), "risk": "Med", "risk_now": "High", "racks_now": 5,
                      "upgraded_at": iso(10), "live": [{"at": iso(5), "racks_so_far": 5, "risk": "Med"},
                                                       {"at": iso(10), "racks_so_far": 64, "risk": "High"}]},
            "INC-2": {"incident_id": "INC-2", "decided_at": iso(-115), "risk": "Low", "risk_now": "Low", "racks_now": 1,
                      "upgraded_at": None, "live": [{"at": iso(-115), "racks_so_far": 1, "risk": "Low"}]}}
    return {"incidents": inc, "order": ["INC-2", "INC-1"], "risk": risk, "recs": {}}


def test_replay_shows_only_what_was_known():
    d = world()
    assert D.queue(d, T0 + timedelta(minutes=4))["incident"].to_list() == ["INC-2"]        # INC-1 not decided yet
    q = D.queue(d, T0 + timedelta(minutes=7)).to_dicts()
    assert q[0]["incident"] == "INC-1" and q[0]["risk"] == "Med" and q[0]["racks"] == 5 and q[0]["status"] == "active"
    assert q[0]["upgraded"] is False and q[0]["minutes"] == 7
    q = D.queue(d, T0 + timedelta(minutes=10)).to_dicts()
    assert q[0]["risk"] == "High" and q[0]["racks"] == 64 and q[0]["upgraded"] is True
    q = D.queue(d, T0 + timedelta(minutes=90)).to_dicts()
    assert q[0]["incident"] == "INC-1" and q[0]["status"] == "ended" and q[0]["minutes"] == 60


def test_hindsight_uses_final_risk_and_keeps_low():
    q = D.queue(world()).to_dicts()
    assert [(r["incident"], r["risk"]) for r in q] == [("INC-1", "High"), ("INC-2", "Low")]


def test_active_first_then_risk():
    d = world()
    d["risk"]["INC-2"]["risk"] = d["risk"]["INC-2"]["risk_now"] = "High"
    d["risk"]["INC-2"]["live"][0]["risk"] = "High"
    q = D.queue(d, T0 + timedelta(minutes=7))
    assert q["incident"].to_list() == ["INC-1", "INC-2"]                                    # active Med before ended High


def test_risk_as_of_boundaries():
    r = world()["risk"]["INC-1"]
    assert D.risk_as_of(r, T0 + timedelta(minutes=5) - timedelta(seconds=1)) is None
    assert D.risk_as_of(r, T0 + timedelta(minutes=5)) == "Med"
    assert D.risk_as_of(r, T0 + timedelta(minutes=10)) == "High"


def test_periods():
    assert D.period(datetime(2005, 10, 1, tzinfo=timezone.utc)) == "train"
    assert D.period(datetime(2005, 12, 1, tzinfo=timezone.utc)) == "dev-test"
    assert D.period(datetime(2005, 12, 25, tzinfo=timezone.utc)) == "hold-out"


def test_no_labels_in_operator_views():
    src = (ROOT / "dashboard" / "data.py").read_text(encoding="utf-8")
    for fn in ("activity", "evidence"):
        body = src.split(f"def {fn}(")[1].split("\ndef ")[0]
        assert not re.search(r"label|is_alert|alerts", body.replace('"""', "").split("return")[1]), fn
    app = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    assert not re.search(r"\"label\"|is_alert|\"alerts\"", app)


@pytest.mark.skipif(not (OUT / "recommendations.json").exists() or not (PROCESSED / "logs.parquet").exists(), reason="needs agent outputs and data/processed")
def test_real_outputs():
    d = D.load(OUT)
    q = D.queue(d)
    assert q.height == len(d["order"]) and set(q["risk"]) <= {"High", "Med", "Low"}
    assert (q["risk"] == "Low").sum() > 0                                                    # Low shown, not hidden
    ev = D.evidence(PROCESSED, ["L-1", "L-2"])
    assert ev.height == 2 and not {"label", "is_alert"} & set(ev.columns)
    act = D.activity(PROCESSED)
    assert set(act.columns) == {"ts", "log lines", "error lines"}


def test_detail_priority_follows_replay_risk():
    app = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    assert "rec.get('priority'" not in app and 'rec.get("priority"' not in app      # the saved priority is the FINAL risk's
    assert "PRIORITY.get(risk" in app
