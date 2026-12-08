"""Strict scoring (the PDF report's rules): same rack, 60 min before until the end (+5 min), 10-min moments.

    python -m evaluation.strict_score    -> data/outputs/scorecard_strict.json   (dev-test period, hold-out excluded)
"""
import json
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.getcwd())
from agents.anomaly_detector.config import VERSION, Config
from agents.anomaly_detector.detect import to_events
from evaluation.early_warnings import split_time

NS = lambda s: s.cast(pl.Datetime("ns", "UTC")).to_numpy().astype("datetime64[ns]").astype(np.int64)
SLACK = int(float(os.environ.get("SLACK_MIN", "5")) * 6e10)
H, GAP = 3600 * 10**9, 600 * 10**9


def load_ep():
    e = pl.read_parquet("data/processed/failure_episodes.parquet")
    if e.schema["start"].time_zone is None:
        e = e.with_columns(pl.col("start", "end").dt.replace_time_zone("UTC"))
    return e.sort("start")


def compute(start, end, scores="data/outputs/scores.parquet") -> dict:
    """Strict scorecard for alerts and failure episodes starting in [start, end)."""
    w = pl.read_parquet(scores, columns=["rack", "ts", "z_max", "flag", "serious"])
    ev = to_events(w, Config())
    ev = ev.filter((pl.col("alert_time") >= start) & (pl.col("alert_time") < end))
    ALL = load_ep()
    As, Ae, Ar = NS(ALL["start"]), NS(ALL["end"]), np.array(ALL["main_rack"].to_list())
    ep = ALL.filter((pl.col("start") >= start) & (pl.col("start") < end))
    es, ee, er = NS(ep["start"]), NS(ep["end"]), np.array(ep["main_rack"].to_list())
    mom = np.cumsum(np.r_[True, np.diff(es) > GAP]) - 1
    n_m = int(mom.max() + 1)
    days = (end - start).total_seconds() / 86400
    by_rack = {r: np.nonzero(Ar == r)[0] for r in np.unique(Ar)}
    test_by_rack = {r: np.nonzero(er == r)[0] for r in np.unique(er)}

    def score(at, ar):
        det = np.zeros(n_m, bool); early = np.zeros(n_m, bool); lead = np.full(n_m, -1.0)
        right = np.zeros(len(at), bool)
        for i, (t, r) in enumerate(zip(at, ar)):
            k = by_rack.get(r, np.zeros(0, int))
            right[i] = np.any(((As[k] > t) & (As[k] <= t + H)) | ((As[k] <= t) & (Ae[k] >= t - SLACK)))
            j = test_by_rack.get(r, np.zeros(0, int))
            m = j[(t >= es[j] - H) & (t - SLACK <= ee[j])]
            det[mom[m]] = True
            for q in j[(t >= es[j] - H) & (t < es[j])]:
                early[mom[q]] = True; lead[mom[q]] = max(lead[mom[q]], (es[q] - t) / 6e10)
        am = int(np.sum(np.r_[True, np.diff(np.sort(at)) > GAP])) if len(at) else 0
        return {"alert_moments_per_day": round(am / days, 2), "rack_alerts_per_day": round(len(at) / days, 2),
                "detected": round(det.mean(), 3), "warned_early": round(early.mean(), 3),
                "alerts_right": round(right.mean(), 3) if len(at) else None,
                "median_warning_min": round(float(np.median(lead[early])), 1) if early.any() else None}

    def rows(e):
        return NS(e["alert_time"]), np.array(e["rack"].to_list())

    out = {"period": [str(start), str(end)], "failure_moments_test": n_m, "days": round(days, 1)}
    out[f"agent2_{VERSION}_all"] = score(*rows(ev))
    out["serious_only"] = score(*rows(ev.filter(pl.col("level") == "serious")))
    rng = np.random.default_rng(0)
    at, ar = rows(ev)
    lo, hi = NS(pl.Series([start]))[0], NS(pl.Series([end]))[0]
    runs = [score(lo + (at - lo + rng.integers(1, hi - lo)) % (hi - lo), ar) for _ in range(20)]
    out["random_time_shifted_avg20"] = {k: round(float(np.mean([r[k] for r in runs if r[k] is not None])), 3) for k in runs[0]}
    return out


if __name__ == "__main__":
    split, end = split_time()
    out = compute(split, end)
    open("data/outputs/scorecard_strict.json", "w").write(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
