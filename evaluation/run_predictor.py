"""Train the teammate's GBM failure predictor on the full BGL hand-off files, score it like Agent 2.

    python -m evaluation.run_predictor [--rare-mode rolling|train] [--fa-budget 3]

Two fixes compared to model/pipeline.py:
1. Rare templates are counted on the past only (rare_mode="rolling", see model/features.py).
2. No labels at prediction time. Training may use labels (it is supervised), but on validation and test
   the model may warn on EVERY rack-window that logged something in the last hour, including ones in the
   middle of a failure: a live system does not know a failure is in progress. (model/features.py `elig`
   removes those rows using the labels, which makes precision look better than it would be live.)
Then the alerts are scored with evaluation/evaluate.py, the same scorecard and test period as Agent 2.

Writes data/outputs/predictor/{metrics.json, risk_alerts.csv, feature_importance.json, model.joblib}
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl

from evaluation.early_warnings import split_time
from evaluation.evaluate import evaluate, evaluate_moments
from model.features import FEATURE_NAMES, build_grid, stack
from model.predictor import explain_cells, train_predictor

DATA, OUT = Path("data/processed"), Path("data/outputs/predictor")
log = logging.getLogger("run_predictor")


def load_table() -> pd.DataFrame:
    t = (pl.scan_parquet(DATA / "logs.parquet").filter(pl.col("rack") != "UNKNOWN")
         .select("parse_ok", (pl.col("ts").dt.epoch("us") / 1e6).alias("ts_epoch"), "rack",
                 pl.col("template_id").alias("tid"), "is_error", pl.col("level").alias("severity"), "is_alert")
         .collect().to_pandas())
    for c in ("rack", "tid", "severity"):
        t[c] = t[c].astype("category")
    return t


def load_episodes() -> pl.DataFrame:
    e = pl.read_parquet(DATA / "failure_episodes.parquet").filter(pl.col("main_rack") != "UNKNOWN")
    if e.schema["start"].time_zone is None:
        e = e.with_columns(pl.col("start", "end").dt.replace_time_zone("UTC"))
    return e


def to_dt(epoch: np.ndarray) -> pl.Series:
    return pl.Series("alert_time", (np.asarray(epoch) * 1e6).astype(np.int64)).cast(pl.Datetime("us", "UTC"))


def alerts(S, mask, thr, lo, hi, grid) -> tuple[np.ndarray, np.ndarray]:
    """Rack-windows with score >= thr; after an alert the rack stays quiet for one horizon (60 min)."""
    m = mask & (S >= thr)
    m[:, :lo] = False
    m[:, hi:] = False
    rr, tt = np.nonzero(m)
    kr, kt, last_r, last_t = [], [], -1, -10 ** 9
    for r, t in zip(rr.tolist(), tt.tolist()):
        if r != last_r or t - last_t >= grid.horizon_w:
            kr.append(r); kt.append(t); last_r, last_t = r, t
    return np.array(kr, np.int64), np.array(kt, np.int64)


def events_of(rr, tt, grid) -> pl.DataFrame:
    return pl.DataFrame({"rack": [grid.racks[r] for r in rr],
                         "alert_time": to_dt(grid.t0 + (tt + 1) * grid.step)})   # end of the window


def f1(m: dict) -> float:
    p, r = m.get("precision") or 0, m.get("recall") or 0
    return 2 * p * r / (p + r) if p + r else 0.0


def pick(S, mask, grid, lo, hi, eps, cands, fa_budget, when):
    """Best failure-moment F1 on the VALIDATION period with false alarms/day <= budget."""
    rows = []
    for thr in sorted(set(float(c) for c in cands)):
        m = evaluate_moments(events_of(*alerts(S, mask, thr, lo, hi, grid), grid), eps, *when)
        rows.append((thr, m))
    ok = [(t, m) for t, m in rows if m["false_alarms_per_day"] is not None and m["false_alarms_per_day"] <= fa_budget]
    if ok:
        return max(ok, key=lambda tm: (f1(tm[1]), tm[0]))
    return min(rows, key=lambda tm: (tm[1]["false_alarms_per_day"] or 1e9, -tm[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rare-mode", default="rolling", choices=["rolling", "train"])
    ap.add_argument("--fa-budget", type=float, default=3.0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    t_start = time.time()
    out = OUT if a.rare_mode == "rolling" else OUT.parent / "predictor_old_rarity"
    out.mkdir(parents=True, exist_ok=True)

    split, end = split_time()                     # same split as Agent 2 (2005-11-01 06:00)
    eps = load_episodes()
    table = load_table()
    step = 300
    t0 = float(np.floor(table["ts_epoch"].min() / step) * step)
    train_end_t = int((split.timestamp() - t0) // step)
    ep_pd = pd.DataFrame({"rack": eps["main_rack"].to_list(), "episode_id": eps["episode_id"].to_list(),
                          "start_epoch": eps["start"].dt.epoch("us").to_numpy() / 1e6,
                          "end_epoch": eps["end"].dt.epoch("us").to_numpy() / 1e6})
    grid = build_grid(table, ep_pd, freq_min=5, horizon_min=60, cooldown_min=30, train_end_t=train_end_t,
                      rare_mode=a.rare_mode)
    del table; gc.collect()
    log.info("grid built in %.0fs", time.time() - t_start)

    res = train_predictor(grid, fa_budget=a.fa_budget)
    clf, b = res["model"], res["masks"]["bounds"]
    log.info("trained in %.0fs", time.time() - t_start)

    # ---- label-free prediction on validation + test
    T, h = grid.n_win, grid.horizon_w
    idx = np.arange(T)[None, :]
    free = (grid.feats["ev60"] > 0) & (idx >= grid.burn_in_w) & (idx < T - h)
    S = np.full(free.shape, np.nan, np.float32)
    for lo, hi in ((b["val_lo"], b["val_hi"]), (b["test_lo"], T - h)):
        m = free.copy(); m[:, :lo] = False; m[:, hi:] = False
        S[m] = clf.predict_proba(stack(grid.feats, m))[:, 1]
    S_naive = grid.feats["er15"]

    ep_epoch = lambda t: datetime.fromtimestamp(grid.t0 + t * grid.step, tz=timezone.utc)
    val_when = (ep_epoch(b["val_lo"]), ep_epoch(b["val_hi"]))
    test_lo, test_hi = b["test_lo"], T - h
    val_scores = S[:, b["val_lo"]:b["val_hi"]][free[:, b["val_lo"]:b["val_hi"]]]
    cands = np.quantile(val_scores, [0.95, 0.98, 0.99, 0.995, 0.997, 0.998, 0.999, 0.9995, 0.9998])
    thr, val_m = pick(S, free, grid, b["val_lo"], b["val_hi"], eps, cands, a.fa_budget, val_when)
    thr_n, val_n = pick(S_naive, free, grid, b["val_lo"], b["val_hi"], eps, [1, 2, 3, 5, 8, 12, 20, 40, 80],
                        a.fa_budget, val_when)

    def score(Sx, th):
        ev = events_of(*alerts(Sx, free, th, test_lo, test_hi, grid), grid)
        return ev, {"by_failure_moment": evaluate_moments(ev, eps, split, end),
                    "by_rack_episode": evaluate(ev, eps, split, end)}

    ev_gbm, test_gbm = score(S, thr)
    _, test_naive = score(S_naive, thr_n)

    # same alert count as Agent 2 (no labels needed to set this: it only counts alerts)
    a2 = json.loads(Path("data/outputs/scorecard.json").read_text())["by_failure_moment"]["full"]
    target = a2["alert_moments_test"]
    test_vals = S[:, test_lo:test_hi][free[:, test_lo:test_hi]]
    best = None
    for q in np.linspace(0.97, 0.99995, 60):
        th = float(np.quantile(test_vals, q))
        n = evaluate_moments(events_of(*alerts(S, free, th, test_lo, test_hi, grid), grid), eps, split, end)["alert_moments_test"]
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (th, n)
    _, test_same = score(S, best[0])

    # ---- outputs
    rr, tt = alerts(S, free, thr, test_lo, test_hi, grid)
    ra = events_of(rr, tt, grid).with_columns(pl.Series("risk", S[rr, tt].round(4)),
                                              pl.Series("why", explain_cells(grid, res["ref_stats"], rr, tt)))
    ra.write_csv(out / "risk_alerts.csv")
    (out / "feature_importance.json").write_text(json.dumps(res["importance"], indent=2), encoding="utf-8")
    joblib.dump({"model": clf, "features": FEATURE_NAMES, "threshold": thr, "horizon_min": 60,
                 "rare_mode": a.rare_mode}, out / "model.joblib")
    metrics = {
        "model": "HistGradientBoostingClassifier: P(failure starts on this rack in the next 60 min)",
        "rare_mode": a.rare_mode, "split": str(split), "end": str(end),
        "train_rows": res["metrics"]["protocol"]["train_rows"],
        "train_positive_rows": res["metrics"]["protocol"]["train_positive_rows"],
        "row_level_test_label_masked": res["metrics"]["row_level"],
        "teammate_scoring_label_masked_per_rack_episode": res["metrics"]["test"],
        "threshold_chosen_on_val": thr, "val_failure_moments": val_m,
        "test_label_free": {"gbm": test_gbm, "naive_er15": test_naive,
                            "gbm_same_alert_count_as_agent2": {"threshold": best[0], **test_same},
                            "agent2_a2-0.4": a2},
        "seconds": round(time.time() - t_start),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    short = {k: v["by_failure_moment"] if isinstance(v, dict) and "by_failure_moment" in v else v
             for k, v in metrics["test_label_free"].items()}
    print(json.dumps({"importance_top6": dict(list(res["importance"].items())[:6]), "test": short,
                      "seconds": metrics["seconds"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
