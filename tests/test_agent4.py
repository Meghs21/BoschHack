"""Agent 4 (risk) tests: the matrix, the rate table, no labels, NO FUTURE DATA in a decision, routing, real-data checks.

Synthetic incidents come from the Agent 3 scenario (tests/test_agent3.py): S3 (R1+R3 same minute), E1+E2 (R2), E3 (R2 again
100 min later -> same rack recent), S1 (3 racks same second -> simultaneous), S2 (3 racks spreading over 12 min).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from agents.risk import run as a4
from agents.risk.config import Config
from agents.risk.features import FEATURES, build, escalated
from agents.risk.score import classify, explain, impact, rate_table
from tests.test_agent2 import write_handoff
from tests.test_agent3 import run_all, scenario3

ROOT = Path(__file__).resolve().parents[1]
DECISION = [f for f in FEATURES] + ["racks_now", "susp_now", "lead_template"]


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = write_handoff(tmp_path_factory.mktemp("a4"), scenario3())
    incs = run_all(d)["incidents"]
    res = a4.run({"data_dir": str(d), "out_dir": str(d / "out"), "incidents": incs})
    return d, incs, res


def _feats(d: Path, incs: list, scores: Path | None = None, logs: Path | None = None) -> pl.DataFrame:
    h = pl.read_csv(d / "out" / "harmless_templates.csv")["template_id"].to_list()
    return build(incs, scores or d / "out" / "scores.parquet", logs or d / "logs.parquet", h, {}, Config())


# ---------------------------------------------------------------- the matrix (unit, all 6 cells + boundaries)
@pytest.mark.parametrize("racks,level", [(1, "single"), (2, "multi"), (7, "multi"), (8, "wide"), (64, "wide")])
def test_impact_boundaries(racks, level):
    assert impact(racks, Config()) == level


@pytest.mark.parametrize("sim,recent,racks,risk", [
    (0, 0, 1, "Low"), (0, 0, 3, "Low"), (0, 0, 8, "Med"),
    (1, 0, 3, "Med"), (0, 1, 1, "Med"), (1, 1, 3, "Med"), (1, 0, 8, "High"), (1, 1, 64, "High")])
def test_matrix_cells(sim, recent, racks, risk):
    df = pl.DataFrame({"simultaneous_now": [sim], "same_rack_recent": [recent], "racks_now": [racks]})
    r = classify(df, Config()).row(0, named=True)
    assert r["risk"] == risk and r["route"] == {"High": "investigate", "Med": "recommend", "Low": "note"}[risk]


def test_rate_table_hand_computed():
    df = pl.DataFrame({"n_hints": [0, 0, 0, 0, 1, 1], "impact": ["single"] * 4 + ["wide"] * 2,
                       "risk": ["Low"] * 4 + ["High"] * 2, "escalated": [False, False, False, True, True, False],
                       "simultaneous_now": [0, 0, 0, 0, 1, 1], "same_rack_recent": [0] * 6})
    t = rate_table(df)
    assert t["base_rate"] == round(2 / 6, 3)
    assert {x["risk"]: x["rate"] for x in t["by_risk"]} == {"High": 0.5, "Low": 0.25}
    assert t["by_hint"]["simultaneous_now"]["1"] == {"simultaneous_now": 1, "n": 2, "rate": 0.5}


def test_empty_training_table_does_not_crash(synth):
    d, _, res = synth                      # the scenario has no incident in its training part
    assert res["risks"] and all(r["reasons"] for r in res["risks"])
    assert json.loads((d / "out" / "risk_table.json").read_text())["incidents"] == 0   # table never sees test incidents


# ---------------------------------------------------------------- behaviour on planted incidents
def test_planted_incidents_get_the_expected_hints(synth):
    d, incs, _ = synth
    f = {r["incident_id"]: r for r in _feats(d, incs).iter_rows(named=True)}
    by_start = {x["start"]: x["incident_id"] for x in incs}
    starts = sorted(by_start)
    s3, e12, e3, s1, s2 = (f[by_start[s]] for s in starts)
    assert s1["simultaneous_now"] == 1 and s1["racks_now"] == 3                  # 3 racks in the same second
    assert s2["simultaneous_now"] == 0 and s2["racks_now"] == 1                  # spreading: only R1 at decision time
    assert e3["same_rack_recent"] == 1 and e12["same_rack_recent"] == 0          # R2 again within 6 h
    assert escalated(next(x for x in incs if x["incident_id"] == s2["incident_id"]), Config())   # it reached new racks


# ---------------------------------------------------------------- leakage: labels and the future
def test_agent4_reads_no_labels():
    for f in (ROOT / "agents/risk").glob("*.py"):
        assert not re.search(r"is_alert|\"label\"|failure_episodes|\"alerts\"", f.read_text(encoding="utf-8")), f.name


def test_flipping_labels_changes_nothing(tmp_path, synth):
    _, _, res = synth
    d2 = write_handoff(tmp_path, scenario3(flip_test_labels=True))
    incs2 = run_all(d2)["incidents"]
    res2 = a4.run({"data_dir": str(d2), "out_dir": str(d2 / "out"), "incidents": incs2})
    key = lambda rs: [(r["incident_id"], r["risk"], r["hints"], r["racks_now"]) for r in rs]
    assert key(res2["risks"]) == key(res["risks"])


def test_no_future_data_in_any_decision(tmp_path, synth):
    """For every incident: cut scores and logs at its decision time -> its decision features are identical."""
    d, incs, _ = synth
    full = {r["incident_id"]: r for r in _feats(d, incs).iter_rows(named=True)}
    scores, logs = pl.read_parquet(d / "out" / "scores.parquet"), pl.read_parquet(d / "logs.parquet")
    for x in incs:
        t = datetime.fromisoformat(x["start"].replace("Z", "+00:00")) + timedelta(minutes=Config().window_min)
        sp, lp = tmp_path / f"s_{x['incident_id']}.parquet", tmp_path / f"l_{x['incident_id']}.parquet"
        scores.filter(pl.col("ts") < t).write_parquet(sp)
        logs.filter(pl.col("ts") < t).write_parquet(lp)
        cut = {r["incident_id"]: r for r in _feats(d, incs, sp, lp).iter_rows(named=True)}[x["incident_id"]]
        assert {k: cut[k] for k in DECISION} == {k: full[x["incident_id"]][k] for k in DECISION}, x["incident_id"]


def test_changing_an_incidents_future_changes_nothing(synth):
    """Make an incident last 10 h and hit 64 racks after its first window: its risk must not move."""
    d, incs, _ = synth
    base = classify(_feats(d, incs), Config()).select("incident_id", "risk")
    i = 0
    edited = [dict(x) for x in incs]
    edited[i] = {**edited[i], "duration_min": 600.0, "n_racks": 64, "racks": edited[i]["racks"],
                 "end": (datetime.fromisoformat(edited[i]["start"].replace("Z", "+00:00")) + timedelta(hours=10)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    after = classify(_feats(d, edited), Config()).select("incident_id", "risk")
    assert after.row(i) == base.row(i)


# ---------------------------------------------------------------- graph routing
def test_graph_branches():
    import graph
    assert graph.after_agent2({"anomalies": []}) == "report"
    assert graph.after_agent2({"anomalies": [{"x": 1}]}) == "correlator"
    assert graph.after_agent3({"incidents": []}) == "report"
    assert graph.after_agent3({"incidents": [{"x": 1}]}) == "risk"


# ---------------------------------------------------------------- real data (skipped if absent)
REAL = ROOT / "data/outputs"


@pytest.mark.skipif(not (REAL / "risk.json").exists(), reason="real outputs not built")
def test_real_every_incident_scored_with_reasons():
    incs = json.loads((REAL / "incidents.json").read_text(encoding="utf-8"))
    risks = json.loads((REAL / "risk.json").read_text(encoding="utf-8"))
    assert [r["incident_id"] for r in risks] == [x["incident_id"] for x in incs]
    for r, x in zip(risks, incs):
        assert r["risk"] in ("Low", "Med", "High") and len(r["reasons"]) >= 2
        assert 1 <= r["racks_now"] <= x["n_racks"]
        assert r["decided_at"] == (datetime.fromisoformat(x["start"].replace("Z", "+00:00")) + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.mark.skipif(not (REAL / "risk_scorecard.json").exists(), reason="real scorecard not built")
def test_real_bands_ordered_on_dev_and_training():
    s = json.loads((REAL / "risk_scorecard.json").read_text())
    assert s["monotonic_on_dev"] and s["ordinal_auc_escalated"] >= 0.55
    t = {x["risk"]: x["rate"] for x in json.loads((REAL / "risk_table.json").read_text())["by_risk"]}
    assert t["Low"] < t["Med"] < t["High"]
    assert datetime.fromisoformat(s["period"][1]) <= datetime.fromisoformat("2005-12-21T00:00:00+00:00")   # hold-out sealed


def test_history_ignores_incidents_still_running():
    """A (R1) starts 00:00 and runs 2 h, escalated. B (R1+R2) starts 00:30. At B's decision A has NOT ended:
    A must not count as 'same rack recent', nor in the past escalation rates."""
    from datetime import timezone
    from agents.risk.features import _history
    t0 = datetime(2005, 7, 1, tzinfo=timezone.utc)
    df = pl.DataFrame({"incident_id": ["A", "B"], "start": [t0, t0 + timedelta(minutes=30)],
                       "end": [t0 + timedelta(hours=2), t0 + timedelta(minutes=35)],
                       "escalated": [True, False], "lead_template": ["T1", "T1"]})
    incs = [{"incident_id": "A", "racks": ["R1"]}, {"incident_id": "B", "racks": ["R1", "R2"]}]
    h = {s.name: s.to_list() for s in _history(df, incs, {"A": {"R1"}, "B": {"R1", "R2"}}, Config())}
    assert h["same_rack_recent"] == [0, 0] and h["lead_past_n"] == [0, 0]
    assert h["past_rate_all"][1] == h["past_rate_all"][0]          # A's outcome not known yet
    assert h["inc_24h"] == [0, 1]                                  # but its START is known


@pytest.mark.skipif(not (REAL / "risk_table.json").exists(), reason="real outputs not built")
def test_real_rate_table_uses_training_incidents_only():
    t = json.loads((REAL / "risk_table.json").read_text())
    split = t["split"].replace(" ", "T")
    incs = json.loads((REAL / "incidents.json").read_text(encoding="utf-8"))
    n_train = sum(datetime.fromisoformat(x["start"].replace("Z", "+00:00")) < datetime.fromisoformat(split) for x in incs)
    assert t["incidents"] == n_train and n_train < len(incs)


# ---------------------------------------------------------------- a4-0.2: live status + type/owner
def _inc(racks_seq, minutes_apart=10):
    t0 = datetime(2005, 11, 10, 12, 0)
    tl = [{"t": (t0 + timedelta(minutes=minutes_apart * k)).strftime("%Y-%m-%dT%H:%M:%SZ"), "racks": n,
           "racks_so_far": n, "lines": 5} for k, n in enumerate(racks_seq)]
    return {"incident_id": "X", "timeline": tl, "n_racks": racks_seq[-1]}


@pytest.mark.parametrize("hint,seq,want", [
    (0, [1, 3, 9], [("Low", 1), ("Med", 9)]),                  # Low stays Low at 3 racks; wide -> Med
    (1, [1, 3, 9], [("Med", 1), ("High", 9)]),
    (1, [9, 20, 64], [("High", 9)]),                           # already High: no change logged
    (0, [1, 1, 1], [("Low", 1)])])
def test_live_upgrades_follow_racks_so_far(hint, seq, want):
    from agents.risk.score import live
    r = {"simultaneous_now": hint, "same_rack_recent": 0}
    tl = live(_inc(seq), r, Config())
    assert [(x["risk"], x["racks_so_far"]) for x in tl] == want
    assert tl[0]["at"] == "2005-11-10T12:05:00Z"               # first decision = end of the first window


def test_live_is_causal_prefix():
    """Cutting the incident's timeline after step k gives exactly the live entries decided by then (final racks ignored)."""
    from agents.risk.score import live
    r = {"simultaneous_now": 1, "same_rack_recent": 0}
    full = live(_inc([1, 2, 5, 9, 30]), r, Config())
    for k in range(1, 6):
        inc = _inc([1, 2, 5, 9, 30])
        inc["timeline"] = inc["timeline"][:k]                 # n_racks stays the FINAL 30 on purpose
        decided_by = (datetime(2005, 11, 10, 12, 5) + timedelta(minutes=10 * (k - 1))).strftime("%Y-%m-%dT%H:%M:%SZ")
        assert live(inc, r, Config()) == [x for x in full if x["at"] <= decided_by], k


@pytest.mark.parametrize("ntpl,app,ftype", [(0, 0.0, "unknown"), (3, 0.49, "system/hardware"), (3, 0.5, "application/job")])
def test_failure_type_rule(ntpl, app, ftype):
    from agents.risk.score import OWNER, failure_type
    assert failure_type({"n_templates_now": ntpl, "app_share": app}) == ftype and ftype in OWNER


def test_type_never_changes_risk(synth):
    """Type/owner is policy: flipping every incident's APP share must not move any risk."""
    d, incs, _ = synth
    f = _feats(d, incs)
    a = classify(f, Config())["risk"].to_list()
    b = classify(f.with_columns((1 - pl.col("app_share")).alias("app_share")), Config())["risk"].to_list()
    assert a == b


@pytest.mark.skipif(not (REAL / "risk.json").exists(), reason="real outputs not built")
def test_real_live_fields_consistent():
    from agents.risk.score import ORDER, OWNER, ROUTE
    for r in json.loads((REAL / "risk.json").read_text(encoding="utf-8")):
        assert ORDER[r["risk_now"]] >= ORDER[r["risk"]] and r["route"] == ROUTE[r["risk_now"]]
        assert r["live"][0]["risk"] == r["risk"] and r["live"][-1]["risk"] == r["risk_now"]
        assert [x["at"] for x in r["live"]] == sorted(x["at"] for x in r["live"])
        assert (r["upgraded_at"] is not None) == (r["risk_now"] != r["risk"])
        assert r["owner"] == OWNER[r["type"]]


@pytest.mark.parametrize("racks,hint", [(1, 0), (3, 1), (8, 0), (8, 1), (64, 1)])
def test_type_never_changes_risk_any_cell(racks, hint):
    """Job vs hardware (APP share 1.0 vs 0.0) gives the same risk in every matrix cell."""
    df = pl.DataFrame({"simultaneous_now": [hint, hint], "same_rack_recent": [0, 0], "racks_now": [racks, racks],
                       "app_share": [0.0, 1.0], "n_templates_now": [2, 2]})
    r = classify(df, Config())["risk"].to_list()
    assert r[0] == r[1]
