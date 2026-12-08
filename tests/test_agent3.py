"""Agent 3 (correlator) tests. Builds on the Agent 2 scenario (tests/test_agent2.py) and adds:
  S3  day 3.0      T_A (APP, 2 lines) on R1 + T_B (KERNEL, 1 line) on R3, same minute -> 1 incident, 2 threads, application/job
  E1+E2 day 3.2    R2 error, then again 20 min later (Agent 2's cooldown hides the 2nd) -> 1 incident, 2 windows, 1 alert
  E3  day 3.2+2h   R2 again, 100 min after E2                                             -> its own incident
  S1  day 3.7      T_SYS on R1, R2, R3 in the same second                                 -> origin "simultaneous"
  S2  day 3.9      T_SPR on R1, then R2 (+6 min), then R3 (+12 min)                       -> origin R1, spread over 3 windows
"""
from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from agents.correlator import run as a3
from agents.correlator.config import Config as C3
from agents.correlator.correlate import group
from evaluation.evaluate_incidents import score
from tests.test_agent2 import _line, at, run_agent2, scenario, write_handoff

ROOT = Path(__file__).resolve().parents[1]


def scenario3(flip_test_labels: bool = False) -> pl.DataFrame:
    base = scenario(flip_test_labels=flip_test_labels).drop("line_no", "log_id")
    e = lambda ts, r, tid: _line(ts, r, tid, err=True, alert=True)
    extra = [e(at(3.0, 1), "R1", "T_A"), e(at(3.0, 1) + timedelta(seconds=5), "R1", "T_A"), e(at(3.0, 2), "R3", "T_B")]
    extra += [e(at(3.7, 1), r, "T_SYS") for r in ("R1", "R2", "R3")]
    extra += [e(at(3.9, 1 + 6 * i), r, "T_SPR") for i, r in enumerate(("R1", "R2", "R3"))]
    df = pl.concat([base, pl.DataFrame(extra).with_columns(pl.col("ts").cast(pl.Datetime("ns", "UTC")))]).sort("ts")
    df = df.with_columns(pl.int_range(1, df.height + 1).alias("line_no"))
    return df.with_columns(
        pl.format("L-{}", pl.col("line_no")).alias("log_id"),
        pl.when(pl.col("template_id") == "T_A").then(pl.lit("APP")).otherwise(pl.lit("KERNEL")).alias("component"),
        pl.when(pl.col("template_id") == "T_A").then(pl.format("{}-M0-N0-I:J18-U01", "rack"))
          .otherwise(pl.format("{}-M1-N4-C:J02-U11", "rack")).alias("node"),
        pl.when(pl.col("template_id") == "T_A").then(pl.format("{}-M0", "rack")).otherwise(pl.format("{}-M1", "rack")).alias("midplane"))


def run_all(d: Path) -> dict:
    run_agent2(d)
    return a3.run({"data_dir": str(d), "out_dir": str(d / "out")})


@pytest.fixture(scope="module")
def inc3(tmp_path_factory):
    d = write_handoff(tmp_path_factory.mktemp("a3"), scenario3())
    return d, run_all(d)["incidents"]


def by_start(incs, day, minutes=0):
    t = at(day, minutes)
    w = (t - timedelta(minutes=t.minute % 5, seconds=t.second)).strftime("%Y-%m-%dT%H:%M:%SZ")
    m = [x for x in incs if x["start"] == w]
    assert len(m) == 1, (w, [x["start"] for x in incs])
    return m[0]


# ---------------------------------------------------------------- behaviour
def test_expected_incidents(inc3):
    _, incs = inc3
    assert [(x["start"], x["racks"]) for x in incs] == [
        (by_start(incs, 3.0, 1)["start"], ["R1", "R3"]),
        (by_start(incs, 3.2, 1)["start"], ["R2"]),
        (by_start(incs, 3.2, 121)["start"], ["R2"]),
        (by_start(incs, 3.7, 1)["start"], ["R1", "R2", "R3"]),
        (by_start(incs, 3.9, 1)["start"], ["R1", "R2", "R3"])]
    assert [x["incident_id"] for x in incs] == [f"INC-{i:04d}" for i in range(1, 6)]


def test_cooldown_hidden_window_stays_in_its_incident(inc3):
    _, incs = inc3
    x = by_start(incs, 3.2, 1)
    assert x["flagged_windows"] == 2 and len(x["anomaly_ids"]) == 1 and x["suspicious_lines"] == 2


def test_simultaneous_origin_is_not_invented(inc3):
    _, incs = inc3
    o = by_start(incs, 3.7, 1)["origin"]
    assert o["simultaneous"] and o["rack"] is None and o["tied_racks"] == ["R1", "R2", "R3"]


def test_spreading_incident_origin_and_spread(inc3):
    _, incs = inc3
    x = by_start(incs, 3.9, 1)
    assert x["origin"]["rack"] == "R1" and not x["origin"]["simultaneous"]
    assert x["spread"]["racks_first_window"] == 1 and x["spread"]["minutes_until_last_rack_joined"] == 10.0
    assert [p["racks_so_far"] for p in x["timeline"]] == [1, 2, 3]


def test_threads_and_kind(inc3):
    _, incs = inc3
    x = by_start(incs, 3.0, 1)
    assert [(t["template_id"], t["lines"]) for t in x["threads"]] == [("T_A", 2), ("T_B", 1)]
    assert x["kind"] == "application/job"
    assert x["node_types"] == {"io_node": 2, "compute_node": 1}
    assert x["midplanes"] == ["R1-M0", "R3-M1"]


def test_evidence_ids_exist_and_belong(inc3):
    d, incs = inc3
    logs = pl.read_parquet(d / "logs.parquet")
    for x in incs:
        ev = logs.filter(pl.col("log_id").is_in(x["evidence_log_ids"]))
        assert ev.height == len(x["evidence_log_ids"]) > 0
        assert set(ev["rack"]) <= set(x["racks"])
        assert x["origin"]["first_log_id"] in x["evidence_log_ids"]


def test_flat_table_matches(inc3):
    d, incs = inc3
    f = pl.read_parquet(d / "out" / "incidents.parquet")
    assert f["incident_id"].to_list() == [x["incident_id"] for x in incs]
    assert f["n_racks"].to_list() == [x["n_racks"] for x in incs]


# ---------------------------------------------------------------- grouping rules (unit, boundaries)
def _fw(rows):
    return pl.DataFrame(rows, orient="row", schema={"rack": pl.Utf8, "ts": pl.Datetime("us", "UTC")}).sort("ts", "rack")


def test_group_any_rack_gap_boundary():
    t = at(3)
    cfg = C3(gap_min=60, same_rack_link_min=60)
    # window ends at t+5; next starts exactly 60 min later -> linked; 1 more minute (61) -> new incident
    assert list(group(_fw([("R1", t), ("R2", t + timedelta(minutes=65))]), cfg)) == [0, 0]
    assert list(group(_fw([("R1", t), ("R2", t + timedelta(minutes=70))]), cfg)) == [0, 1]


def test_group_same_rack_link_beats_small_gap():
    t = at(3)
    cfg = C3(gap_min=10, same_rack_link_min=60)
    inc = group(_fw([("R1", t), ("R2", t + timedelta(minutes=40)), ("R1", t + timedelta(minutes=50))]), cfg)
    assert inc[0] == inc[2] == inc[1]          # R1 again within 60 min pulls the run together


def test_group_never_chains_across_big_gaps():
    t = at(3)
    inc = group(_fw([("R1", t + timedelta(hours=h)) for h in range(5)]), C3(gap_min=10, same_rack_link_min=30))
    assert len(set(inc)) == 5


# ---------------------------------------------------------------- leakage
def test_correlator_reads_no_labels():
    for f in (ROOT / "agents/correlator").glob("*.py"):
        assert not re.search(r"is_alert|\"label\"|failure_episodes|\"alerts\"", f.read_text(encoding="utf-8")), f.name


def test_flipping_test_labels_changes_nothing(tmp_path, inc3):
    _, incs = inc3
    incs2 = run_all(write_handoff(tmp_path, scenario3(flip_test_labels=True)))["incidents"]
    strip = lambda xs: [{k: v for k, v in x.items() if k != "anomaly_ids"} for x in xs]
    assert strip(incs2) == strip(incs)


# ---------------------------------------------------------------- metric
def test_incident_metric_hand_computed():
    H = 3600
    st, en = np.array([0, 10 * H]), np.array([600, 10 * H + 600])
    mom = np.array([300, -1800, 5 * H])           # 2 inside/just before incident 0, 1 nowhere
    m = score(st, en, mom, n_alerts=8)
    assert (m["purity"], m["coverage"], m["merged"], m["split"], m["compression"]) == (0.5, round(2 / 3, 3), 0.5, 0.0, 4.0)


# ---------------------------------------------------------------- real data (skipped if absent)
@pytest.mark.skipif(not (ROOT / "data/outputs/incident_scorecard.json").exists(), reason="real outputs not built")
def test_real_incidents_quality():
    r = json.loads((ROOT / "data/outputs/incident_scorecard.json").read_text())["test_with_chosen_gap"]
    assert r["purity"] >= 0.9 and r["coverage"] >= 0.95 and r["split"] <= 0.05 and r["compression"] >= 10


@pytest.mark.parametrize("text,dump", [("<*> <*> <*> <*>", True), ("", True), ("8:01bb0800 9:00000028", True), ("<*>=<*> ffffffff <*> <*>", True), ("deadbeef cafe", False),
                                       ("rts panic! - stopping execution", False), ("CE sym <*> at <*> mask <*>", False)])
def test_dump_template_detection(text, dump):
    from agents.correlator.correlate import is_dump
    assert is_dump(text) is dump
