"""Grade Agent 3 incidents against failure moments (labels used here only).

    python -m evaluation.evaluate_incidents     -> data/outputs/incident_scorecard.json

A failure moment = episode starts on any rack chained within 10 min (same as strict_score).
An incident MATCHES a moment when the moment starts in [incident start - 60 min, incident end] (60 min early, or during).
  compression  = Agent 2 alerts / incidents
  purity       = incidents matching >= 1 failure moment         (how many incidents are real)
  coverage     = failure moments matched by >= 1 incident       (how many failures we see as incidents)
  merged       = incidents matching > 1 failure moment          (too coarse)
  split        = failure moments matched by > 1 incident        (too fine)
Gap sweep: the any-rack gap is chosen on the TRAINING period (lowest merged + split, ties -> smaller gap). Test is only reported.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from agents.correlator.config import Config
from agents.correlator.correlate import flagged_windows, group
from evaluation.early_warnings import split_time

DATA, OUT = Path("data/processed"), Path("data/outputs")
H, GAP = 3600, 600


def failure_moments(lo, hi) -> np.ndarray:
    e = pl.read_parquet(DATA / "failure_episodes.parquet")
    if e.schema["start"].time_zone is None:
        e = e.with_columns(pl.col("start").dt.replace_time_zone("UTC"))
    s = np.sort(e.filter((pl.col("start") >= lo) & (pl.col("start") < hi))["start"].to_numpy()
                .astype("datetime64[s]").astype(np.int64))
    return s[np.r_[True, np.diff(s) > GAP]] if len(s) else s


def incident_spans(fw: pl.DataFrame, inc: np.ndarray, step_s: int = 300) -> tuple[np.ndarray, np.ndarray]:
    t = fw["ts"].to_numpy().astype("datetime64[s]").astype(np.int64)
    k = inc.max() + 1
    st, en = np.full(k, np.iinfo(np.int64).max), np.full(k, np.iinfo(np.int64).min)
    np.minimum.at(st, inc, t)
    np.maximum.at(en, inc, t + step_s)
    return st, en


def score(st: np.ndarray, en: np.ndarray, mom: np.ndarray, n_alerts: int | None = None) -> dict:
    M = (mom[None, :] >= st[:, None] - H) & (mom[None, :] <= en[:, None])
    r = lambda x: round(float(x), 3)
    out = {"incidents": int(len(st)), "failure_moments": int(len(mom)),
           "purity": r(M.any(1).mean()) if len(st) else None, "coverage": r(M.any(0).mean()) if len(mom) else None,
           "merged": r((M.sum(1) > 1).mean()) if len(st) else None, "split": r((M.sum(0) > 1).mean()) if len(mom) else None,
           "median_duration_min": r(np.median((en - st) / 60)) if len(st) else None}
    if n_alerts is not None:
        out["compression"] = r(n_alerts / max(len(st), 1))
    return out


def main():
    split, end = split_time()
    s_split = int(np.datetime64(split.replace(tzinfo=None), "s").astype(np.int64))
    s_end = int(np.datetime64(end.replace(tzinfo=None), "s").astype(np.int64))      # hold-out start (sealed)
    fw = flagged_windows(OUT / "scores.parquet")
    alerts = json.loads((OUT / "anomalies.json").read_text(encoding="utf-8"))
    a_start = np.array([np.datetime64(a["window"]["start"].rstrip("Z"), "s").astype(np.int64) for a in alerts])
    mom_tr, mom_te = failure_moments(fw["ts"].min(), split), failure_moments(split, end)

    sweep = []
    for gap in (5, 10, 15, 20, 30, 60):
        st, en = incident_spans(fw, group(fw, Config(gap_min=gap)))
        tr, te = st < s_split, (st >= s_split) & (st < s_end)
        sweep.append({"gap_min": gap, "train": score(st[tr], en[tr], mom_tr, int((a_start < s_split).sum())),
                      "test": score(st[te], en[te], mom_te, int(((a_start >= s_split) & (a_start < s_end)).sum()))})
    best = min(sweep, key=lambda r: (r["train"]["merged"] + r["train"]["split"], r["gap_min"]))
    res = {"chosen_gap_min_on_training": best["gap_min"], "test_with_chosen_gap": best["test"],
           "train_with_chosen_gap": best["train"], "sweep": sweep}

    # baseline: every Agent 2 alert is its own "incident" (no correlation at all)
    a_end = np.array([np.datetime64(a["window"]["end"].rstrip("Z"), "s").astype(np.int64) for a in alerts])
    te = a_start >= s_split
    res["baseline_no_correlation_test"] = score(a_start[te], a_end[te], mom_te, int(te.sum()))
    (OUT / "incident_scorecard.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "sweep"}, indent=1))
    for r in sweep:
        print(r["gap_min"], "train", {k: r["train"][k] for k in ("incidents", "purity", "coverage", "merged", "split")},
              "| test", {k: r["test"][k] for k in ("incidents", "purity", "coverage", "merged", "split")})


if __name__ == "__main__":
    main()
