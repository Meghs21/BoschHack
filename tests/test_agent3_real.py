"""Agent 3 on the REAL BGL outputs: invariants that must hold for every incident, plus robustness.
Skipped when data/outputs/incidents.json is not built."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from agents.correlator.config import Config
from agents.correlator.correlate import flagged_windows, group

ROOT = Path(__file__).resolve().parents[1]
OUT, DATA = ROOT / "data/outputs", ROOT / "data/processed"
pytestmark = pytest.mark.skipif(not (OUT / "incidents.json").exists(), reason="real outputs not built")


@pytest.fixture(scope="module")
def real():
    incs = json.loads((OUT / "incidents.json").read_text(encoding="utf-8"))
    alerts = json.loads((OUT / "anomalies.json").read_text(encoding="utf-8"))
    fw = flagged_windows(OUT / "scores.parquet")
    return incs, alerts, fw


def T(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


# ---------------------------------------------------------------- conservation: nothing lost, nothing counted twice
def test_every_flagged_window_in_exactly_one_incident(real):
    incs, _, fw = real
    assert sum(x["flagged_windows"] for x in incs) == fw.height


def test_every_alert_in_exactly_one_incident(real):
    incs, alerts, _ = real
    ids = Counter(a for x in incs for a in x["anomaly_ids"])
    assert set(ids) == {a["anomaly_id"] for a in alerts} and max(ids.values()) == 1


def test_ids_unique_and_ordered(real):
    incs, _, _ = real
    assert [x["incident_id"] for x in incs] == [f"INC-{i:04d}" for i in range(1, len(incs) + 1)]
    assert [x["start"] for x in incs] == sorted(x["start"] for x in incs)


# ---------------------------------------------------------------- internal consistency of each record
def test_incident_fields_consistent(real):
    incs, _, _ = real
    for x in incs:
        s, e = T(x["start"]), T(x["end"])
        assert e > s and x["duration_min"] == round((e - s).total_seconds() / 60, 1) and x["duration_min"] >= 5
        assert x["n_racks"] == len(x["racks"]) == len(set(x["racks"])) and "UNKNOWN" not in x["racks"]
        assert x["timeline"][-1]["racks_so_far"] == x["n_racks"]
        so_far = [p["racks_so_far"] for p in x["timeline"]]
        assert so_far == sorted(so_far)                                      # spread never shrinks
        assert x["spread"]["peak_racks"] <= x["n_racks"]
        assert sum(t["lines"] for t in x["threads"]) <= x["suspicious_lines"]
        assert len(x["threads"]) <= Config().max_threads and x["n_threads"] >= len(x["threads"])


def test_origin_rules(real):
    incs, _, _ = real
    for x in incs:
        o = x["origin"]
        if o["simultaneous"]:
            assert o["rack"] is None and len(o["tied_racks"]) > 1 and set(o["tied_racks"]) <= set(x["racks"])
        else:
            assert o["rack"] in x["racks"] and o["tied_racks"] == []
        if o["first_log_id"]:                                                # origin time lies inside the incident
            assert T(x["start"]) <= T(o["time"]) < T(x["end"])


def test_kind_matches_components(real):
    incs, _, _ = real
    for x in incs:
        c = x["components"]
        if not c:
            assert x["kind"] == "unknown"
        else:
            app = c.get("APP", 0) / sum(c.values())
            assert x["kind"] == ("application/job" if app >= 0.5 else "system/hardware")


def test_incidents_do_not_overlap_in_time(real):
    incs, _, _ = real
    for a, b in zip(incs, incs[1:]):
        assert T(b["start"]) >= T(a["end"]) or set(a["racks"]).isdisjoint(b["racks"]), (a["incident_id"], b["incident_id"])


@pytest.mark.skipif(not (DATA / "logs.parquet").exists(), reason="data/processed not built")
def test_evidence_lines_exist_on_incident_racks_and_time(real):
    import duckdb
    incs, _, _ = real
    sample = incs[:: max(1, len(incs) // 150)]
    rows = duckdb.connect().execute(
        f"SELECT log_id, rack, ts FROM read_parquet('{(DATA / 'logs.parquet').as_posix()}') WHERE log_id IN (SELECT unnest(?))",
        [[i for x in sample for i in x["evidence_log_ids"]]]).fetchall()
    found = {r[0]: (r[1], r[2]) for r in rows}
    for x in sample:
        for i in x["evidence_log_ids"]:
            rack, ts = found[i]
            assert rack in x["racks"], (x["incident_id"], i)
            assert T(x["start"]) <= ts < T(x["end"]), (x["incident_id"], i)   # aware datetimes compare across zones


# ---------------------------------------------------------------- robustness
def test_deterministic(real):
    _, _, fw = real
    assert (group(fw, Config()) == group(fw, Config())).all()


def test_stable_under_small_perturbation(real):
    """Drop 5% of flagged windows at random: the incident count should move by only a few percent."""
    _, _, fw = real
    base = len(set(group(fw, Config())))
    rng = np.random.default_rng(0)
    for _ in range(5):
        keep = rng.random(fw.height) > 0.05
        n = len(set(group(fw.filter(pl.Series(keep)), Config())))
        assert abs(n - base) / base <= 0.05, (n, base)


def test_independent_of_input_row_order(real):
    """Shuffled input (re-sorted by the function's contract) gives the same incidents."""
    _, _, fw = real
    shuffled = fw.sample(fraction=1.0, shuffle=True, seed=1).sort("ts", "rack")
    assert (group(shuffled, Config()) == group(fw, Config())).all()


def test_no_numeric_only_threads(real):
    """Register-dump templates (Agent 1 splits them into ~550 templates) must be one DUMP thread, never '<*> <*> ...'."""
    incs, _, _ = real
    for x in incs:
        for t in x["threads"]:
            assert t["template_id"] == "DUMP" or t["text"].replace("<*>", "").strip(), (x["incident_id"], t)
