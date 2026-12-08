"""Advisor tools. Planted world (tmp files), all times 2005-11-18 UTC:
  INC-B  R01      08:00-08:10  memory_cpu, Low  (ended before A: may be "similar" / "history")
  INC-A  R01,R02  10:00-10:30  memory_cpu, decided 10:05 Med, live 10:10 High (R02 joined in window 10:05-10:10)
  INC-C  R01      12:00-12:10  memory_cpu, Low  (AFTER A: must never be "similar" to A)
"""
from __future__ import annotations

import inspect
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from agents.recommender.recommend import PRIORITY

from agents.advisor import tools as T
from agents.advisor.tools import Context, call

ROOT = Path(__file__).resolve().parents[1]
D0 = datetime(2005, 11, 18, tzinfo=timezone.utc)
at = lambda h, m=0, s=0: D0 + timedelta(hours=h, minutes=m, seconds=s)
iso = lambda h, m=0: at(h, m).isoformat().replace("+00:00", "Z")


def inc(iid, h0, h1, racks, first_racks):
    return {"incident_id": iid, "start": iso(*h0), "end": iso(*h1), "duration_min": (at(*h1) - at(*h0)).total_seconds() / 60,
            "racks": racks, "n_racks": len(racks), "midplanes": [r + "-M0" for r in racks], "kind": "system/hardware",
            "origin": {"rack": "R01", "first_log_id": "L-1"}, "spread": {"racks_first_window": first_racks},
            "timeline": [], "threads": []}


@pytest.fixture()
def ctx(tmp_path):
    data, out = tmp_path / "p", tmp_path / "o"
    data.mkdir(); out.mkdir()
    A = inc("INC-A", (10, 0), (10, 30), ["R01", "R02"], 1) | {"threads": [
        {"template_id": "T20", "text": "machine check <*>", "lines": 2, "racks": 2, "first": at(10, 2).isoformat(), "first_log_id": "L-1"},
        {"template_id": "T50", "text": "rts panic! - stopping execution", "lines": 1, "racks": 1, "first": at(10, 20).isoformat(), "first_log_id": "L-3"}]}
    B, C = inc("INC-B", (8, 0), (8, 10), ["R01"], 1), inc("INC-C", (12, 0), (12, 10), ["R01"], 1)
    (out / "incidents.json").write_text(json.dumps([B, A, C]))
    (out / "risk.json").write_text(json.dumps([
        {"incident_id": "INC-B", "decided_at": iso(8, 5), "risk": "Low", "risk_now": "Low", "racks_now": 1, "upgraded_at": None,
         "live": [{"at": iso(8, 5), "racks_so_far": 1, "risk": "Low"}], "reasons": ["r"], "hints": []},
        {"incident_id": "INC-A", "decided_at": iso(10, 5), "risk": "Med", "risk_now": "High", "racks_now": 1, "upgraded_at": iso(10, 10),
         "live": [{"at": iso(10, 5), "racks_so_far": 1, "risk": "Med"}, {"at": iso(10, 10), "racks_so_far": 2, "risk": "High"}],
         "reasons": ["r"], "hints": []},
        {"incident_id": "INC-C", "decided_at": iso(12, 5), "risk": "Low", "risk_now": "Low", "racks_now": 1, "upgraded_at": None,
         "live": [{"at": iso(12, 5), "racks_so_far": 1, "risk": "Low"}], "reasons": ["r"], "hints": []}]))
    rec = lambda i, claims: {"incident_id": i, "category": "memory_cpu", "title": "Node hardware fault", "owner": "sysadmins",
                             "claims": claims, "actions": ["x"], "verified": True}
    (out / "recommendations.json").write_text(json.dumps([
        rec("INC-B", [{"kind": "thread", "log_id": "L-9"}]),
        rec("INC-A", [{"kind": "precursor", "log_id": "L-1", "before_log_id": "L-3"}, {"kind": "node", "log_id": "L-2"}]),
        rec("INC-C", [{"kind": "thread", "log_id": "L-8"}])]))
    L = [("L-9", at(8, 5), "R01", "R01-M0-N1-C:J13-U01", "T20", "machine check interrupt", "KERNMC"),
         ("L-1", at(10, 2), "R01", "R01-M0-N1-C:J13-U01", "T20", "machine check interrupt", "KERNMC"),
         ("L-4", at(10, 3), "R09", "R09-M0-N0-C:J02-U01", "T20", "machine check interrupt", "-"),
         ("L-2", at(10, 8), "R02", "R02-M0-N4-C:J05-U11", "T20", "machine check interrupt", "KERNMC"),
         ("L-3", at(10, 20), "R01", "R01-M0-N1-C:J13-U01", "T50", "rts panic! - stopping execution", "KERNRTSP"),
         ("L-8", at(12, 3), "R01", "R01-M0-N1-C:J13-U01", "T20", "machine check interrupt", "KERNMC")]
    pl.DataFrame({"log_id": [r[0] for r in L], "ts": [r[1] for r in L], "rack": [r[2] for r in L], "node": [r[3] for r in L],
                  "level": "FATAL", "component": "KERNEL", "template_id": [r[4] for r in L], "message": [r[5] for r in L],
                  "is_error": True, "line_no": list(range(len(L))), "label": [r[6] for r in L], "is_alert": [r[6] != "-" for r in L]}
                 ).with_columns(pl.col("ts").dt.cast_time_unit("ns")).write_parquet(data / "logs.parquet")
    pl.DataFrame({"template_id": ["T20", "T50"], "template": ["machine check <*>", "rts panic! - stopping execution"]}).write_parquet(data / "templates.parquet")
    pl.DataFrame({"rack": ["R01", "R02", "R01", "R01"], "ts": [at(10, 0), at(10, 5), at(8, 0), at(12, 0)], "flag": True}
                 ).with_columns(pl.col("ts").dt.cast_time_unit("ns")).write_parquet(out / "scores.parquet")
    return Context(data_dir=data, out_dir=out)


# ---------------------------------------------------------------- schemas / dispatcher
def test_schemas_match_functions():
    assert {t["name"] for t in T.TOOLS} == set(T.REGISTRY)
    for t in T.TOOLS:
        params = [p for p in inspect.signature(T.REGISTRY[t["name"]]).parameters if p != "ctx"]
        sch = t["input_schema"]
        assert set(sch["properties"]) == set(params), t["name"]
        req = {p for p, v in inspect.signature(T.REGISTRY[t["name"]]).parameters.items() if p != "ctx" and v.default is inspect._empty}
        assert set(sch["required"]) == req, t["name"]
        assert sch["additionalProperties"] is False and len(t["description"]) > 20
        json.dumps(t)


def test_dispatcher_errors_are_returned_not_raised(ctx):
    assert "unknown tool" in call(ctx, "rm_rf", {})["error"]
    assert "missing ['incident_id']" in call(ctx, "get_incident", {})["error"]
    assert "unknown ['x']" in call(ctx, "get_metrics", {"x": 1})["error"]
    assert "unknown incident" in call(ctx, "get_incident", {"incident_id": "INC-Z"})["error"]


# ---------------------------------------------------------------- hindsight answers
def test_list_incidents_order_and_filters(ctx):
    r = call(ctx, "list_incidents", {})
    assert [x["incident_id"] for x in r["incidents"]] == ["INC-A", "INC-C", "INC-B"]     # High first, then newest; Low kept
    assert call(ctx, "list_incidents", {"risk": "Low"})["total"] == 2
    assert call(ctx, "list_incidents", {"rack": "R02"})["total"] == 1
    assert [x["incident_id"] for x in call(ctx, "list_incidents", {"active_at": iso(10, 15)})["incidents"]] == ["INC-A"]
    assert call(ctx, "list_incidents", {"limit": 1})["total"] == 3 and len(call(ctx, "list_incidents", {"limit": 1})["incidents"]) == 1


def test_similar_and_history_are_past_only(ctx):
    s = call(ctx, "similar_incidents", {"incident_id": "INC-A"})
    assert [x["incident_id"] for x in s["incidents"]] == ["INC-B"]                       # INC-C is later: never similar
    h = call(ctx, "rack_history", {"rack": "R01", "before": iso(10, 0)})
    assert [x["incident_id"] for x in h["incidents"]] == ["INC-B"]
    assert call(ctx, "rack_history", {"rack": "R01", "before": iso(13, 0)})["total"] == 3


def test_evidence_and_logs(ctx):
    e = call(ctx, "get_evidence", {"incident_id": "INC-A"})
    assert [x["log_id"] for x in e["lines"]] == ["L-1", "L-2", "L-3"] and e["lines"][0]["cited_as"] == ["precursor"]
    s = call(ctx, "search_logs", {"start": iso(10, 0), "end": iso(11, 0), "rack": "R01"})
    assert [x["log_id"] for x in s["lines"]] == ["L-1", "L-3"]
    assert [x["log_id"] for x in call(ctx, "search_logs", {"start": iso(0), "end": iso(23), "text": "rts"})["lines"]] == ["L-3"]
    t = call(ctx, "top_templates", {"start": iso(10, 0), "end": iso(11, 0)})
    assert t["templates"][0] == {"template_id": "T20", "lines": 3, "racks": 3, "example_log_id": "L-1", "text": "machine check <*>"}


# ---------------------------------------------------------------- replay: no future
def test_replay_hides_the_future(ctx):
    ctx.as_of = at(10, 4)
    assert "not decided" in call(ctx, "get_incident", {"incident_id": "INC-A"})["error"]
    assert [x["incident_id"] for x in call(ctx, "list_incidents", {})["incidents"]] == ["INC-B"]
    ctx.as_of = at(10, 6)
    g = call(ctx, "get_incident", {"incident_id": "INC-A"})
    assert (g["risk_now"], g["n_racks"], g["racks"], g["active"], g["end"], g["duration_min"]) == ("Med", 1, ["R01"], True, None, 6.0)
    assert [t["template_id"] for t in g["threads"]] == ["T20"] and "lines" not in g["threads"][0]    # final counts hidden
    assert g["risk"]["upgraded_at"] is None and len(g["risk"]["live"]) == 1 and "note" in g and "spread" not in g
    assert g["recommendation"]["priority"] == PRIORITY["Med"]                       # not the final High's P1
    assert [x["log_id"] for x in call(ctx, "get_evidence", {"incident_id": "INC-A"})["lines"]] == ["L-1"]
    assert [x["log_id"] for x in call(ctx, "search_logs", {"start": iso(10, 0), "end": iso(23)})["lines"]] == ["L-1", "L-4"]
    assert call(ctx, "rack_history", {"rack": "R01", "before": iso(23)})["total"] == 1
    tt = call(ctx, "top_templates", {"start": iso(10), "end": iso(23)})["templates"][0]
    assert (tt["lines"], tt["racks"]) == (2, 2)                                         # L-1 (R01) + L-4 (R09); L-2 at 10:08 is future
    ctx.as_of = at(10, 12)
    g = call(ctx, "get_incident", {"incident_id": "INC-A"})
    assert (g["risk_now"], g["n_racks"], g["racks"]) == ("High", 2, ["R01", "R02"]) and g["risk"]["upgraded_at"] == iso(10, 10)
    assert g["recommendation"]["priority"] == PRIORITY["High"]


# ---------------------------------------------------------------- answer checker
def test_check_answer_accepts_backed_text(ctx):
    r = call(ctx, "check_answer", {"text": "Machine check on R01-M0-N1-C:J13-U01 (L-1), then R02 (L-2).", "incident_id": "INC-A"})
    assert r["ok"], r["problems"]


@pytest.mark.parametrize("text,why", [
    ("See L-404.", "does not exist"),
    ("See L-4.", "is not a line of INC-A"),          # other rack
    ("See L-8.", "is not a line of INC-A"),          # after the incident
    ("Also R07 failed.", "rack R07 is not part"),
    ("Replace R01-M0-N7-C:J01-U01 (L-1).", "not backed by any cited line"),
])
def test_check_answer_catches(ctx, text, why):
    r = call(ctx, "check_answer", {"text": text, "incident_id": "INC-A"})
    assert not r["ok"] and any(why in p for p in r["problems"]), r


# ---------------------------------------------------------------- no labels
def test_no_label_in_any_tool_output(ctx):
    outs = [call(ctx, n, a) for n, a in [("list_incidents", {}), ("get_incident", {"incident_id": "INC-A"}),
                                         ("get_evidence", {"incident_id": "INC-A"}), ("search_logs", {"start": iso(0), "end": iso(23)}),
                                         ("top_templates", {"start": iso(0), "end": iso(23)}), ("similar_incidents", {"incident_id": "INC-A"}),
                                         ("rack_history", {"rack": "R01", "before": iso(23)})]]
    blob = json.dumps(outs, default=str)
    assert not re.search(r"\"label\"|is_alert|KERNMC|KERNRTSP", blob)


def test_no_label_columns_read():
    src = (ROOT / "agents" / "advisor" / "tools.py").read_text(encoding="utf-8").split('"""', 2)[2]   # code after the docstring
    assert not re.search(r"\"label\"|is_alert|failure_episodes|get_episode", src)


# ---------------------------------------------------------------- real data
@pytest.mark.skipif(not (ROOT / "data" / "outputs" / "recommendations.json").exists() or not (ROOT / "data/processed/logs.parquet").exists(), reason="needs agent outputs and data/processed")
def test_real_tools_smoke():
    c = Context(data_dir=ROOT / "data" / "processed", out_dir=ROOT / "data" / "outputs")
    for n, a in [("list_incidents", {"limit": 100}), ("get_incident", {"incident_id": "INC-0384"}), ("get_evidence", {"incident_id": "INC-0384"}),
                 ("similar_incidents", {"incident_id": "INC-0384"}), ("get_metrics", {}),
                 ("search_logs", {"start": "2005-11-18T13:30:00Z", "end": "2005-11-19T13:30:00Z", "limit": 500})]:
        r = call(c, n, a)
        assert "error" not in r, (n, r)
        assert all(len(v) <= T.MAX_ROWS for v in r.values() if isinstance(v, list)), n
    g = call(c, "get_incident", {"incident_id": "INC-0384"})
    assert call(c, "check_answer", {"text": " ".join(g["recommendation"]["actions"]), "incident_id": "INC-0384"})["ok"]
