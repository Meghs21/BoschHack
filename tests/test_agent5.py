"""Agent 5 (recommender + evidence checker).

Planted mini world (tmp logs.parquet): one incident on racks R01/R02, 10:00-10:30, with
  a machine check on R01 at 10:02 (hardware), an rts panic on R01 at 10:05 and R02 at 10:06 (job abort), and lines
  OUTSIDE the incident (other rack, after the end) that must never be cited.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

import graph
from agents.recommender import run as rec_run
from agents.recommender.check import check, lookup, recount
from agents.recommender.playbook import categorize
from agents.recommender.recommend import Config, category_lines, hardware_templates, main_category, recommend

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs"
T0 = datetime(2005, 11, 2, 10, 0, tzinfo=timezone.utc)
iso = lambda m: (T0 + timedelta(minutes=m)).isoformat()

TEMPLATES = {"T20": "machine check <*>", "T50": "rts panic! - stopping execution", "T269": "Lustre mount FAILED : <*> : block_id : location",
             "T9": "instruction cache parity error corrected", "T999": "something nobody has seen"}
LINES = [  # log_id, minute, rack, node, template, message, is_error, label
    ("L-1", 2, "R01", "R01-M0-N1-C:J13-U01", "T20", "machine check interrupt", True, "KERNMC"),
    ("L-2", 5, "R01", "R01-M0-N1-C:J13-U01", "T50", "rts panic! - stopping execution", True, "KERNRTSP"),
    ("L-3", 6, "R02", "R02-M1-N0-C:J02-U11", "T50", "rts panic! - stopping execution", True, "KERNRTSP"),
    ("L-4", 7, "R01", "R01-M0-N1-C:J13-U01", "T50", "rts panic! - stopping execution", True, "-"),
    ("L-5", 8, "R09", "R09-M0-N0-C:J02-U01", "T50", "rts panic! - stopping execution", True, "-"),   # other rack
    ("L-6", 45, "R01", "R01-M0-N1-C:J13-U01", "T50", "rts panic! - stopping execution", True, "-"),  # after the end
    ("L-7", 9, "R02", "R02-M1-N0-C:J02-U11", "T999", "something nobody has seen", True, "-"),
]


def incident(**kw):
    x = {"incident_id": "INC-0001", "start": iso(0), "end": iso(30), "racks": ["R01", "R02"], "midplanes": ["R01-M0", "R02-M1"],
         "origin": {"rack": "R01", "first_log_id": "L-1", "simultaneous": False, "tied_racks": []},
         "threads": [{"template_id": "T50", "text": TEMPLATES["T50"], "lines": 3, "racks": 2, "first": iso(5), "first_log_id": "L-2"},
                     {"template_id": "T999", "text": TEMPLATES["T999"], "lines": 1, "racks": 1, "first": iso(9), "first_log_id": "L-7"}]}
    return x | kw


@pytest.fixture()
def world(tmp_path):
    data, out = tmp_path / "processed", tmp_path / "outputs"
    data.mkdir(); out.mkdir()
    pl.DataFrame({"log_id": [r[0] for r in LINES], "ts": [T0 + timedelta(minutes=r[1]) for r in LINES],
                  "rack": [r[2] for r in LINES], "node": [r[3] for r in LINES], "template_id": [r[4] for r in LINES],
                  "message": [r[5] for r in LINES], "is_error": [r[6] for r in LINES], "label": [r[7] for r in LINES],
                  "line_no": list(range(len(LINES)))}).with_columns(pl.col("ts").dt.cast_time_unit("ns")).write_parquet(data / "logs.parquet")
    pl.DataFrame({"template_id": list(TEMPLATES), "template": list(TEMPLATES.values())}).write_parquet(data / "templates.parquet")
    x = incident()
    (out / "incidents.json").write_text(json.dumps([x]), encoding="utf-8")
    (out / "risk.json").write_text(json.dumps([{"incident_id": "INC-0001", "risk": "Med", "risk_now": "High", "route": "investigate"}]))
    return {"data_dir": str(data), "out_dir": str(out)}


# ---------------------------------------------------------------- playbook
@pytest.mark.parametrize("msg,cat", [
    ("machine check interrupt (bit=0x1d): L2 dcache unit data parity error", "memory_cpu"),
    ("data TLB error interrupt", "memory_cpu"),
    ("external input interrupt (unit=0x02 bit=0x00): uncorrectable torus error", "interconnect"),
    ("Error receiving packet on tree network, expecting type 57 instead of type 3", "interconnect"),
    ("ciod: Error reading message prefix after LOGIN_MESSAGE on CioStream socket to 172.16.96.116:56214", "io_node_comm"),
    ("Lustre mount FAILED : bglio11 : block_id : location", "filesystem"),
    ("ciod: LOGIN chdir(/p/gb1/stella/RAPTOR/2183) failed: Input/output error", "filesystem"),
    ("ciod: LOGIN chdir(/home/x) failed: No such file or directory", "job_config"),
    ("ciod: Error creating node map from file /p/gb2/x.map: No child processes", "job_config"),
    ("rts: kernel terminated for reason 1004rts: bad message header", "job_abort"),
    ("MailboxMonitor::serviceMailboxes() lib_ido_error: -1019 socket closed", "control_network"),
    ("MidplaneSwitchController::receiveTrain() iap failed: R72-M1-L1-U18-A", "control_network"),
    ("ciodb exited abnormally due to signal: Aborted", "control_network"),
    ("Power Good signal deactivated: R73-M1-N5. A service action may be required.", "power_thermal"),
    ("monitor caught java.lang.UnsupportedOperationException: power module U69 not present", "power_thermal"),
    ("no ethernet link", "ethernet"),
    ("kernel panic", "kernel_crash"),
    ("invalid <*>", "crash_dump"),
    ("round toward <*>", "crash_dump"),
    ("this text matches nothing", "unknown"),
])
def test_playbook_categories(msg, cat):
    assert categorize("Tx", msg)["id"] == cat


def test_dump_thread_and_order():
    assert categorize("DUMP", "")["id"] == "crash_dump"
    assert categorize("Tx", "machine check interrupt (bit=0x09): Torus/Tree/GI read error 0")["id"] == "interconnect"  # order matters


def test_main_category_rules():
    th = lambda tid, txt, m, n=1: {"template_id": tid, "text": txt, "first": iso(m), "lines": n, "first_log_id": f"L-{m}"}
    abort, fs, dump, unk = th("T50", "rts panic!", 5, 2), th("T269", "Lustre mount FAILED", 3, 1), th("DUMP", "", 1, 50), th("T9", "zzz", 0, 9)
    assert main_category([abort, fs, dump, unk])[0]["id"] == "filesystem"          # earliest CAUSE; dump/unknown never main
    assert main_category([abort, fs], "most_lines")[0]["id"] == "job_abort"
    assert main_category([dump])[0]["id"] == "crash_dump"
    assert main_category([unk, dump])[0]["id"] == "unknown"
    assert main_category([])[0]["id"] == "no_threads"


# ---------------------------------------------------------------- recommender
def _rec(world, x=None, cfg=Config()):
    data = Path(world["data_dir"])
    x = x or incident()
    hw = hardware_templates(TEMPLATES, cfg)
    lines = category_lines([x], data / "logs.parquet", tuple(hw))
    return recommend(x, {"risk_now": "High", "route": "investigate"}, lines, {}, cfg, hw, TEMPLATES), x


def test_hardware_before_symptom_becomes_main(world):
    r, _ = _rec(world)
    assert r["category"] == "memory_cpu" and r["claims"][0]["kind"] == "precursor"
    assert r["claims"][0]["log_id"] == "L-1" and r["claims"][0]["before_log_id"] == "L-2"
    assert [a["category"] for a in r["also_seen"]] == ["job_abort", "unknown"]
    assert r["priority"].startswith("P1") and r["owner"] == "system administrators"


def test_no_precursor_when_hardware_comes_after(world):
    x = incident(threads=[{"template_id": "T50", "text": TEMPLATES["T50"], "lines": 3, "racks": 2, "first": iso(1), "first_log_id": "L-2"}])
    r, _ = _rec(world, x)
    assert r["category"] == "job_abort" and not any(c["kind"] == "precursor" for c in r["claims"])


def test_rule_can_be_switched_off(world):
    r, _ = _rec(world, cfg=Config(hardware_first=()))
    assert r["category"] == "job_abort"


def test_counts_and_nodes_only_from_the_incident(world):
    # a second, later incident on R01 widens the scanned time range: lines after INC-0001's end must still be excluded
    later = incident(incident_id="INC-0002", start=iso(40), end=iso(60), racks=["R01"], midplanes=["R01-M0"])
    data = Path(world["data_dir"])
    lines = category_lines([incident(), later], data / "logs.parquet")
    assert lines.filter(pl.col("incident_id") == "INC-0001")["log_id"].to_list() == ["L-2", "L-3", "L-4", "L-7"]
    assert lines.filter(pl.col("incident_id") == "INC-0002")["log_id"].to_list() == ["L-6"]
    r, _ = _rec(world, cfg=Config(hardware_first=()))
    spread = next(c for c in r["claims"] if c["kind"] == "spread")
    assert (spread["lines"], spread["nodes"]) == (3, 2)                    # L-5 (other rack) and L-6 (after end) excluded
    nodes = [c for c in r["claims"] if c["kind"] == "node"]
    assert nodes[0] == {"kind": "node", "node": "R01-M0-N1-C:J13-U01", "lines": 2, "log_id": "L-2"}
    text = " ".join(r["actions"])
    assert "L-5" not in text and "L-6" not in text and "R09" not in text and "{" not in text


# ---------------------------------------------------------------- checker
def _checked(world, r, x):
    data = Path(world["data_dir"])
    ids = {c["log_id"] for c in r["claims"]} | {c.get("before_log_id") for c in r["claims"]} | set(re.findall(r"L-\d+", " ".join(r["actions"])))
    return check(r, x, lookup(ids - {None}, data / "logs.parquet"), TEMPLATES,
                 recount([r], {x["incident_id"]: x}, data / "logs.parquet").get(x["incident_id"], {}))


def test_clean_recommendation_passes(world):
    r, x = _rec(world)
    assert _checked(world, r, x) == []


@pytest.mark.parametrize("mutate,why", [
    (lambda r: r["claims"][1].update(log_id="L-404"), "does not exist"),
    (lambda r: r["claims"][1].update(log_id="L-5"), "not on the incident's racks"),
    (lambda r: r["claims"][1].update(log_id="L-6"), "outside the incident"),
    (lambda r: r["claims"][1].update(lines=999), "claims 999 lines"),
    (lambda r: next(c for c in r["claims"] if c["kind"] == "node").update(lines=7), "logs have"),
    (lambda r: next(c for c in r["claims"] if c["kind"] == "node").update(node="R01-M0-N9-C:J01-U01"), "not R01-M0-N9"),
    (lambda r: r["actions"].append("See L-6 on R09."), "which no claim backs"),
    (lambda r: r["actions"].append("Also check R09."), "rack R09"),
    (lambda r: r["actions"].append("Replace R01-M0-N7-C:J01-U01."), "no cited line backs"),
    (lambda r: r["claims"][0].update(log_id="L-4"), "does not come before"),
    (lambda r: r["claims"][0].update(log_id="L-2"), "is not a memory_cpu line"),
])
def test_checker_catches_planted_errors(world, mutate, why):
    r, x = _rec(world)
    assert r["claims"][0]["kind"] == "precursor"
    mutate(r)
    problems = _checked(world, r, x)
    assert any(why in p["reason"] for p in problems), problems


# ---------------------------------------------------------------- loop
def test_loop_repairs_then_verifies(world):
    out = rec_run.run(world)
    assert [h["problems"] for h in out["rec_history"]] == [0] and out["recommendations"][0]["verified"]
    recs = out["recommendations"]
    recs[0]["claims"][1]["log_id"] = "L-404"                                   # corrupted hand-off
    p = rec_run.check_all(world, recs)
    assert p and rec_run.check_all(world, rec_run.repair(world, recs, p, 1)) == []   # round 1 rebuilds from the source


def test_loop_drops_what_keeps_failing(world, monkeypatch):
    real = rec_run.build

    def buggy(state, only=None, cfg=None):                                     # a recommender bug that survives rebuilding
        recs = real(state, only, cfg)
        for r in recs:
            r["claims"].append({"kind": "thread", "category": r["category"], "template_id": "T50", "text": "x", "lines": 1,
                                "racks": 1, "log_id": "L-5"})
        return recs
    monkeypatch.setattr(rec_run, "build", buggy)
    out = rec_run.run(world)
    h = [x["problems"] for x in out["rec_history"]]
    assert h[0] > 0 and h[1] > 0 and h[-1] == 0 and len(h) == 3
    r = out["recommendations"][0]
    assert r["verified"] and len(r["dropped_claims"]) == 1 and r["dropped_claims"][0]["log_id"] == "L-5"


def test_dropped_precursor_falls_back_to_symptom(world):
    recs = rec_run.build(world)
    recs[0]["claims"][0]["log_id"] = "L-4"                                    # precursor no longer before the symptom
    p = rec_run.check_all(world, recs)
    r = rec_run.repair(world, recs, p, 2)[0]
    assert r["category"] == "job_abort" and r["dropped_claims"][0]["kind"] == "precursor"
    assert rec_run.check_all(world, [r]) == []


def test_graph_loop_routing():
    assert graph.after_checker({"rec_problems": [1], "rec_round": 1}) == "recommender"
    assert graph.after_checker({"rec_problems": [1], "rec_round": 2}) == "recommender"
    assert graph.after_checker({"rec_problems": [1], "rec_round": 3}) == "report"
    assert graph.after_checker({"rec_problems": [], "rec_round": 1}) == "report"


def test_graph_nodes_run_the_loop(world):
    s = dict(world, trace=[])
    s |= graph.recommender_node(s)
    s |= graph.checker_node(s)
    assert s["rec_round"] == 1 and s["rec_problems"] == [] and s["recommendations"][0]["verified"]
    assert (Path(world["out_dir"]) / "recommendations.json").exists()


# ---------------------------------------------------------------- no labels
def test_no_label_use_static():
    for f in (ROOT / "agents" / "recommender").glob("*.py"):
        src = f.read_text(encoding="utf-8")
        assert not re.search(r"\blabel\b|is_alert|alert_share|failure_episodes", src), f.name


def test_flipped_labels_change_nothing(world):
    a = rec_run.build(world)
    p = Path(world["data_dir"]) / "logs.parquet"
    df = pl.read_parquet(p)
    df.with_columns(pl.when(pl.col("label") == "-").then(pl.lit("KERNPAN")).otherwise(pl.lit("-")).alias("label")).write_parquet(p)
    assert rec_run.build(world) == a


# ---------------------------------------------------------------- real data
REAL = OUT / "recommendations.json"


@pytest.mark.skipif(not REAL.exists(), reason="run python -m agents.recommender.run first")
def test_real_every_incident_verified():
    recs = json.loads(REAL.read_text(encoding="utf-8"))
    inc = json.loads((OUT / "incidents.json").read_text(encoding="utf-8"))
    risk = {r["incident_id"]: r for r in json.loads((OUT / "risk.json").read_text(encoding="utf-8"))}
    assert [r["incident_id"] for r in recs] == [x["incident_id"] for x in inc]
    for r in recs:
        assert r["verified"] is True and not r["dropped_claims"], r["incident_id"]
        assert r["risk_now"] == risk[r["incident_id"]]["risk_now"]
        assert not re.search(r"[{}]", " ".join(r["actions"]))
        if r["category"] not in ("no_threads",):
            assert r["claims"], r["incident_id"]


@pytest.mark.skipif(not (OUT / "recommendation_scorecard.json").exists(), reason="run evaluation.evaluate_recommendations first")
def test_real_scorecard():
    s = json.loads((OUT / "recommendation_scorecard.json").read_text(encoding="utf-8"))
    assert "2005-12-21" in s["dev_end"]                                          # hold-out not touched
    assert s["rule_choice_on_training"]["earliest"] > s["rule_choice_on_training"]["most_lines"]
    for p in ("train", "dev"):
        assert s[p]["main_eq_first_failure"] >= s[p]["baseline_majority_category"] + 0.4
    assert s["dev"]["main_eq_first_failure"] >= 0.85
    assert set(s["tag_category"].values()) <= {
        "memory_cpu", "io_node_comm", "filesystem", "job_abort", "interconnect", "job_config", "control_network",
        "power_thermal", "kernel_crash", "ethernet"}
    assert len(s["tag_category"]) == 41
