"""SEALED hold-out scorer (period: evaluation/periods.py HOLDOUT_START -> data end).

    python -m evaluation.score_holdout --final "why now"      -> data/outputs/holdout_scorecard.json

Run it ONCE, at the very end, after every agent and setting is frozen. Never tune on its result.
Every opening is appended to data/outputs/holdout_log.json (time, versions, reason). A second opening
needs --again and must be reported: after that the hold-out is no longer fresh.
No other script may score data at or after HOLDOUT_START (tests/test_holdout.py checks this).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

DATA, OUT = Path("data/processed"), Path("data/outputs")
LOG = OUT / "holdout_log.json"


def _versions() -> dict:
    from agents.anomaly_detector.config import VERSION as A2
    from agents.correlator.config import VERSION as A3
    from agents.recommender.recommend import VERSION as A5
    from agents.risk.config import VERSION as A4
    return {"agent2": A2, "agent3": A3, "agent4": A4, "agent5": A5}


def score_all() -> dict:
    from agents.correlator.config import Config as C3
    from agents.correlator.correlate import flagged_windows, group
    from evaluation.evaluate import evaluate_windows
    from evaluation.evaluate_incidents import failure_moments, incident_spans, score
    from evaluation.periods import HOLDOUT_START as H
    from evaluation.strict_score import compute

    w = pl.read_parquet(DATA / "windows_5m_rack.parquet", columns=["rack", "ts", "alerts"])
    end = w.filter(pl.col("rack") != "UNKNOWN")["ts"].max()
    scored = pl.read_parquet(OUT / "scores.parquet")
    out = {"period": [str(H), str(end)], "versions": _versions()}
    out["by_window"] = evaluate_windows(scored, w, H, {
        "agent2": pl.col("flag"), "any_error_line": pl.col("errors") >= 1,
        "errors_ge_3_old_rule": pl.col("errors") >= 3})
    out["strict"] = compute(H, end)

    fw = flagged_windows(OUT / "scores.parquet")
    st, en = incident_spans(fw, group(fw, C3()))
    h = int(np.datetime64(H.replace(tzinfo=None), "s").astype(np.int64))
    alerts = json.loads((OUT / "anomalies.json").read_text(encoding="utf-8"))
    n_alerts = sum(a["window"]["start"] >= H.strftime("%Y-%m-%dT%H:%M:%SZ") for a in alerts)
    out["incidents"] = score(st[st >= h], en[st >= h], failure_moments(H, end), n_alerts)
    if (OUT / "risk.parquet").exists():
        from evaluation.evaluate_risk import score_period
        out["risk_agent4"] = score_period(H, end + timedelta(minutes=5))
    if (OUT / "recommendations.json").exists():
        from evaluation.evaluate_recommendations import score_period as rec_period
        out["recommendations_agent5"] = rec_period(H, end + timedelta(minutes=5))
    if (OUT / "risk.json").exists():
        from evaluation.evaluate_pipeline import score_period as pipe_period
        out["pipeline_end_to_end"] = pipe_period(H, end + timedelta(minutes=5), out["by_window"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", metavar="REASON", required=True, help="why the hold-out is opened now")
    ap.add_argument("--again", action="store_true", help="allow a second opening (must be reported)")
    a = ap.parse_args()
    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
    if log and not a.again:
        raise SystemExit(f"hold-out already opened {len(log)}x (last {log[-1]['when']}). Use --again and report it.")
    res = score_all()
    log.append({"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reason": a.final,
                "versions": res["versions"], "opening": len(log) + 1})
    LOG.write_text(json.dumps(log, indent=1), encoding="utf-8")
    (OUT / "holdout_scorecard.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
