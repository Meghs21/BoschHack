"""Agent 2 (a2-0.5) test suite: behaviour, edge cases, leakage, metamorphic, metrics, real-data regression.

Synthetic scenario (4 days, racks R1-R3 + UNKNOWN; train = first 70% of time, test = the rest), every rack logs
2 INFO lines per 5 min. Planted cases, each with ONE expected outcome:
  E1  R2 day 3.2   1 never-seen error line                  -> 1 serious alert on R2
  E2  R2 +20 min   same error again                         -> held back by the 60-min cooldown
  E3  R2 +120 min  same error again                         -> 2nd alert on R2
  E4  R1 day 3.5   50 lines of a template harmless in train -> no alert
  E5  R3 day 3.6   20x normal INFO volume                   -> no alert, logged as load spike
  E6  R2 hour 3    error during the first 24 h (warm-up)    -> no alert (no baseline yet)
  E7  UNKNOWN 3.4  never-seen errors on the UNKNOWN rack    -> no alert (rack excluded)
  E8  R3 day 3.3   error line that failed to parse          -> no alert
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from agents.anomaly_detector import run as a2
from agents.anomaly_detector.config import Config
from agents.anomaly_detector.detect import _z_one_rack
from agents.anomaly_detector.template_filter import learn_harmless
from evaluation.evaluate import evaluate_moments, evaluate_windows

T0 = datetime(2005, 6, 1, tzinfo=timezone.utc)
DAYS = 4
ROOT = Path(__file__).resolve().parents[1]


def at(day: float, minutes: float = 0) -> datetime:
    return T0 + timedelta(days=day, minutes=minutes)


def win(ts: datetime) -> str:
    """Start of the 5-min window holding ts, as Agent 2 writes it."""
    return (ts - timedelta(minutes=ts.minute % 5, seconds=ts.second, microseconds=ts.microsecond)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _line(ts, rack, tid, err=False, alert=False, ok=True, msg=None):
    return {"ts": ts, "rack": rack, "template_id": tid if ok else None, "is_error": err, "is_alert": alert,
            "parse_ok": ok, "message": msg or f"{tid} message", "level": "FATAL" if err else "INFO"}


def scenario(rename: dict | None = None, flip_test_labels: bool = False) -> list[dict]:
    rows = []
    for k in range(DAYS * 288):
        t = T0 + timedelta(minutes=5 * k)
        for r in ("R1", "R2", "R3", "UNKNOWN"):
            rows += [_line(t + timedelta(seconds=10), r, "T_INFO"), _line(t + timedelta(seconds=70), r, "T_INFO")]
        if k % 24 == 0:                                   # every 2 h: a FATAL line that is routinely harmless
            rows.append(_line(t + timedelta(seconds=30), "R1", "T_HARM", err=True))
    bad = lambda ts, r="R2", tid="T_BAD": _line(ts, r, tid, err=True, alert=True)
    rows += [bad(at(3.2, 1)), bad(at(3.2, 21)), bad(at(3.2, 121))]                       # E1, E2, E3
    rows += [_line(at(3.5, 1) + timedelta(seconds=i), "R1", "T_HARM", err=True) for i in range(50)]   # E4
    rows += [_line(at(3.6, 1) + timedelta(seconds=i), "R3", "T_INFO") for i in range(40)]             # E5
    rows.append(bad(at(0, 181), tid="T_WARM"))                                                     # E6
    rows += [bad(at(3.4, 1) + timedelta(seconds=i), r="UNKNOWN", tid="T_UNK") for i in range(5)]    # E7
    rows.append(_line(at(3.3, 1), "R3", "T_X", err=True, ok=False))                                # E8
    df = pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("ns", "UTC"))).sort("ts")
    df = df.with_columns(pl.int_range(1, df.height + 1).alias("line_no"))
    df = df.with_columns(pl.format("L-{}", pl.col("line_no")).alias("log_id"))
    if rename:
        df = df.with_columns(pl.col("rack").replace(rename))
    if flip_test_labels:
        split = T0 + timedelta(days=DAYS * 0.7)
        df = df.with_columns(pl.when(pl.col("ts") >= split).then(~pl.col("is_alert")).otherwise(pl.col("is_alert")).alias("is_alert"))
    return df


def write_handoff(d: Path, logs: pl.DataFrame) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    logs.write_parquet(d / "logs.parquet")
    first = logs.filter(pl.col("parse_ok")).group_by("template_id").agg(pl.col("ts").min().alias("f"))
    w = (logs.join(first, on="template_id", how="left")
         .group_by("rack", pl.col("ts").dt.truncate("5m"))
         .agg(pl.len().alias("total"), pl.col("is_error").sum().cast(pl.Int64).alias("errors"),
              pl.col("template_id").n_unique().alias("unique_templates"),
              pl.col("template_id").filter(pl.col("ts").dt.truncate("5m") == pl.col("f").dt.truncate("5m")).n_unique().alias("new_templates"),
              pl.col("is_alert").sum().cast(pl.Int64).alias("alerts"))
         .with_columns((pl.col("errors") / pl.col("total")).alias("error_ratio"), pl.col("ts").cast(pl.Datetime("us", "UTC"))))
    w.write_parquet(d / "windows_5m_rack.parquet")
    return d


def run_agent2(d: Path) -> dict:
    return a2.run({"data_dir": str(d), "out_dir": str(d / "out"), "rebuild": True, "config": Config()})


def _alerts(res):
    return [(a["service"], a["window"]["start"], a["level"]) for a in res["anomalies"]]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = write_handoff(tmp_path_factory.mktemp("a2"), scenario())
    return d, run_agent2(d)


# ---------------------------------------------------------------- behaviour: the planted cases
def test_exactly_the_expected_alerts(base):
    _, res = base
    got = _alerts(res)
    assert [g[0] for g in got] == ["R2", "R2"], got                  # E1 + E3 only
    assert all(g[2] == "serious" for g in got)
    assert got[0][1] == win(at(3.2, 1))                               # E1 window
    assert got[1][1] == win(at(3.2, 121))                             # E3 window (E2 held back)


def test_single_unseen_error_on_quiet_rack_alerts(base):           # E1: 1 line is enough (z = 1/0.25 = 4)
    _, res = base
    a = res["anomalies"][0]
    assert a["signal"] == "susp_errors" and a["observed"] == 1 and a["baseline"] == 0 and a["score"] >= 4


def test_harmless_template_storm_is_silent(base):                  # E4
    _, res = base
    assert not [a for a in res["anomalies"] if a["service"] == "R1"]


def test_load_spike_suppressed_and_logged(base):                   # E5
    _, res = base
    assert not [a for a in res["anomalies"] if a["service"] == "R3"]
    assert any(s["rack"] == "R3" for s in res["suppressed"])


def test_no_alert_during_warmup(base):                             # E6
    _, res = base
    assert all(a["window"]["start"] >= at(1).strftime("%Y-%m-%dT%H:%M:%SZ") for a in res["anomalies"])


def test_unknown_rack_and_unparsed_lines_ignored(base):            # E7, E8
    _, res = base
    assert not [a for a in res["anomalies"] if a["service"] in ("UNKNOWN",)]
    assert not [a for a in res["anomalies"] if a["service"] == "R3"]


def test_evidence_points_to_the_real_lines(base):
    d, res = base
    logs = pl.read_parquet(d / "logs.parquet")
    for a in res["anomalies"]:
        ids = a["evidence_log_ids"]
        assert ids, a
        ev = logs.filter(pl.col("log_id").is_in(ids))
        assert ev.height == len(ids)                                    # every id exists
        assert set(ev["rack"]) == {a["service"]}                        # on the alert's rack
        assert ev["template_id"][0] == "T_BAD" or "T_BAD" in ev["template_id"].to_list()  # suspicious line shown
        lo = datetime.strptime(a["window"]["start"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        hi = datetime.strptime(a["window"]["end"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        assert ev["ts"].min() >= lo and ev["ts"].max() < hi


def test_output_records_have_required_fields(base):
    _, res = base
    need = {"anomaly_id", "service", "level", "window", "signal", "observed", "baseline", "score", "top_templates",
            "evidence_log_ids", "blast_radius", "detector_version"}
    for a in res["anomalies"]:
        assert need <= a.keys() and a["detector_version"] == "a2-0.5"


def test_harmless_list_learned(base):
    d, res = base
    h = pl.read_csv(d / "out" / "harmless_templates.csv")
    assert h["template_id"].to_list() == ["T_HARM"]
    assert any("harmless error templates learned on training: 1" in x for x in res["detection_decisions"])


# ---------------------------------------------------------------- leakage
def test_labels_in_test_period_change_nothing(tmp_path, base):
    """Flip every label after the split: a leak-free detector gives the same alerts."""
    _, res = base
    res2 = run_agent2(write_handoff(tmp_path, scenario(flip_test_labels=True)))
    assert _alerts(res2) == _alerts(res)


def test_detector_code_never_reads_labels():
    """Only template_filter.py (training rows) and run.py (scorecard) may touch labels."""
    for f in ("detect.py", "evidence.py", "config.py"):
        src = (ROOT / "agents/anomaly_detector" / f).read_text(encoding="utf-8")
        assert not re.search(r"is_alert|\"label\"|failure_episodes|\"alerts\"", src), f


def test_harmless_list_uses_training_rows_only():
    split = at(2.8)
    rows = [_line(at(1) + timedelta(minutes=i), "R1", "A", err=True) for i in range(30)]          # harmless in train
    rows += [_line(at(3) + timedelta(minutes=i), "R1", "B", err=True) for i in range(30)]         # only after split
    lz = pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("ns", "UTC"))).lazy()
    assert learn_harmless(lz, split, Config())["template_id"].to_list() == ["A"]


def test_baseline_is_past_only():
    """Appending future data must not change any earlier z-score (causality)."""
    rng = np.random.default_rng(0)
    x = rng.poisson(0.3, 900).astype(float)
    _, z_short = _z_one_rack(x[:600], 288, 0.25)
    _, z_long = _z_one_rack(x, 288, 0.25)
    np.testing.assert_array_equal(z_short, z_long[:600])


# ---------------------------------------------------------------- boundaries
@pytest.mark.parametrize("n,alerts,expect", [
    (20, 0, True),    # exactly min_count -> judged
    (19, 0, False),   # one short -> not judged, stays suspicious
    (20, 1, False),   # 1/20 = 5% -> NOT < 5% -> stays suspicious
    (40, 1, True),    # 2.5% -> harmless
])
def test_harmless_thresholds(n, alerts, expect):
    rows = [_line(at(1) + timedelta(minutes=i), "R1", "A", err=True, alert=i < alerts) for i in range(n)]
    lz = pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("ns", "UTC"))).lazy()
    assert (learn_harmless(lz, at(2), Config()).height == 1) == expect


def test_error_at_window_edge_lands_in_one_window():
    t = pl.Series([at(3, 4) + timedelta(seconds=59, microseconds=999_999), at(3, 5)]).cast(pl.Datetime("ns", "UTC"))
    w = t.dt.truncate("5m").to_list()
    assert w[0] != w[1] and w[1] == at(3, 5)


def test_empty_quiet_data_raises_no_alerts(tmp_path):
    logs = scenario().filter(pl.col("template_id") == "T_INFO")          # nothing but INFO lines
    res = run_agent2(write_handoff(tmp_path, logs))
    assert res["anomalies"] == []


# ---------------------------------------------------------------- metamorphic
def test_renaming_racks_renames_alerts_only(tmp_path, base):
    _, res = base
    res2 = run_agent2(write_handoff(tmp_path, scenario(rename={"R2": "R9"})))
    assert [(("R2" if s == "R9" else s), w, l) for s, w, l in _alerts(res2)] == _alerts(res)


def test_adding_harmless_noise_adds_no_alerts(tmp_path, base):
    _, res = base
    logs = scenario()
    extra = logs.filter((pl.col("template_id") == "T_HARM") & (pl.col("ts") >= at(3))).with_columns(
        (pl.col("ts") + timedelta(seconds=1)).cast(pl.Datetime("ns", "UTC")).alias("ts"), pl.lit("R3").alias("rack"))
    logs = pl.concat([logs.drop("line_no", "log_id"), extra.drop("line_no", "log_id")]).sort("ts")
    logs = logs.with_columns(pl.int_range(1, logs.height + 1).alias("line_no")).with_columns(pl.format("L-{}", pl.col("line_no")).alias("log_id"))
    assert _alerts(run_agent2(write_handoff(tmp_path, logs))) == _alerts(res)


# ---------------------------------------------------------------- metrics are computed correctly
def _scored(rows):
    return pl.DataFrame(rows, orient="row", schema={"rack": pl.Utf8, "ts": pl.Datetime("us", "UTC"), "total": pl.Int64, "flag": pl.Boolean})


def test_window_metrics_hand_computed():
    s = at(3)
    scored = _scored([("R1", s, 5, True), ("R1", s + timedelta(minutes=5), 5, True),
                      ("R2", s, 5, False), ("R2", s + timedelta(minutes=5), 5, True)])
    labels = pl.DataFrame({"rack": ["R1", "R2", "R2"], "ts": [s, s, s + timedelta(minutes=5)], "alerts": [1, 1, 0]},
                          schema={"rack": pl.Utf8, "ts": pl.Datetime("us", "UTC"), "alerts": pl.Int64})
    m = evaluate_windows(scored, labels, s, {"x": pl.col("flag")})["x"]
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 1)
    assert m["precision"] == round(1 / 3, 3) and m["recall"] == 0.5


def test_window_metrics_perfect_and_empty():
    s = at(3)
    scored = _scored([("R1", s, 5, True), ("R2", s, 5, False)])
    labels = pl.DataFrame({"rack": ["R1"], "ts": [s], "alerts": [3]}, schema={"rack": pl.Utf8, "ts": pl.Datetime("us", "UTC"), "alerts": pl.Int64})
    r = evaluate_windows(scored, labels, s, {"perfect": pl.col("flag"), "never": pl.lit(False)})
    assert r["perfect"]["f1"] == 1.0
    assert r["never"]["recall"] == 0.0 and r["never"]["precision"] is None


def test_one_failure_on_64_racks_counts_once():
    s = at(3)
    eps = pl.DataFrame({"start": [s] * 64, "main_rack": [f"R{i:02d}" for i in range(64)]},
                       schema={"start": pl.Datetime("us", "UTC"), "main_rack": pl.Utf8})
    ev = pl.DataFrame({"rack": ["R00"], "alert_time": [s - timedelta(minutes=30)]},
                      schema={"rack": pl.Utf8, "alert_time": pl.Datetime("us", "UTC")})
    m = evaluate_moments(ev, eps, at(2.8), at(4))
    assert m["failure_moments_test"] == 1 and m["recall_early"] == 1.0 and m["precision"] == 1.0


# ---------------------------------------------------------------- regression on the real BGL outputs (skipped if absent)
REAL = ROOT / "data/outputs/scorecard.json"


@pytest.mark.skipif(not REAL.exists(), reason="real outputs not built")
def test_real_bgl_quality_does_not_regress():
    meta = json.loads((ROOT / "data/outputs/meta.json").read_text())
    if meta["version"] != "a2-0.5":
        pytest.skip("outputs are from another version")
    w = json.loads(REAL.read_text())["by_window"]
    assert w["agent2"]["f1"] >= 0.95 and w["agent2"]["precision"] >= 0.90 and w["agent2"]["recall"] >= 0.97
    assert w["agent2"]["f1"] > w["errors_ge_3_old_rule"]["f1"] + 0.15


@pytest.mark.skipif(not (ROOT / "data/outputs/anomalies.json").exists() or not (ROOT / "data/processed/logs.parquet").exists(), reason="real outputs or data/processed not built")
def test_real_evidence_ids_exist_on_the_right_rack():
    import duckdb
    an = json.loads((ROOT / "data/outputs/anomalies.json").read_text())
    sample = an[:: max(1, len(an) // 200)]                 # ~200 anomalies across the whole period
    pairs = [(i, a["service"]) for a in sample for i in a["evidence_log_ids"]]
    got = dict(duckdb.connect().execute(
        f"SELECT log_id, rack FROM read_parquet('{(ROOT / 'data/processed/logs.parquet').as_posix()}') "
        "WHERE log_id IN (SELECT unnest(?))", [[p[0] for p in pairs]]).fetchall())
    assert all(got.get(i) == r for i, r in pairs)


def test_baseline_excludes_current_window():
    """median[i] must be the median of x[i-288 : i], i.e. the current window is NOT part of its own baseline."""
    rng = np.random.default_rng(1)
    x = rng.random(700)                      # continuous values: shifting the window by one changes the median
    med, _ = _z_one_rack(x, 288, 0.25)
    for i in (288, 300, 451, 699):
        assert med[i] == np.median(x[i - 288:i]), i
