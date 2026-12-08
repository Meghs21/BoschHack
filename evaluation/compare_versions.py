"""Is a2-0.5 really better than a2-0.4? Four checks, window-level anomaly detection.

    python -m evaluation.compare_versions     -> data/outputs/compare_versions.json

Each version is represented by its alert rule (checked against the full Agent 2 runs on the 70% split:
a2-0.4 flags windows with errors >= 3 and error_ratio >= 0.2, 4,825 vs 4,832 windows;
a2-0.5 flags windows with >= 1 suspicious error, F1 0.955 vs 0.954), so many splits run in seconds.

1. Several splits: train on the first 50/60/70/80% of time, test on the rest. The harmless list is relearned on each training part.
2. Bootstrap: resample test DAYS 1000x (days keep storms together), 95% interval of the F1 gain.
3. Sensitivity: harmless_min_count x harmless_max_share on a VALIDATION slice inside training (never the test set).
4. Error analysis on the 70% split: what the remaining false alarms and misses are.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluation.periods import dev_end   # scoring stops at the sealed hold-out

DATA, OUT = Path("data/processed"), Path("data/outputs")


def load():
    # error lines only: all label lines are FATAL error lines, so labels and both signals come from these
    e = (pl.scan_parquet(DATA / "logs.parquet")
         .filter(pl.col("parse_ok") & pl.col("is_error") & (pl.col("rack") != "UNKNOWN"))
         .select("rack", pl.col("ts").dt.truncate("5m").alias("w"), "ts", "template_id", "is_alert").collect())
    tot = (pl.read_parquet(DATA / "windows_5m_rack.parquet", columns=["rack", "ts", "total"])
           .rename({"ts": "w"}).with_columns(pl.col("w").cast(e.schema["w"])))
    return e, tot


def harmless(e: pl.DataFrame, lo, hi, min_count=20, max_share=0.05) -> list:
    return (e.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)).group_by("template_id")
            .agg(pl.len().alias("n"), pl.col("is_alert").mean().alias("s"))
            .filter((pl.col("n") >= min_count) & (pl.col("s") < max_share))["template_id"].to_list())


def windows(e, tot, lo, hi, harm) -> pl.DataFrame:
    """One row per rack-window with >= 1 error line in [lo, hi). Windows with no error lines are true negatives for both rules."""
    return (e.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
            .with_columns(pl.col("template_id").is_in(harm).alias("h"))
            .group_by("rack", "w").agg(pl.len().alias("errors"), (~pl.col("h")).sum().alias("susp"),
                                       pl.col("is_alert").any().alias("y"))
            .join(tot, on=["rack", "w"], how="left")
            .with_columns(((pl.col("errors") >= 3) & (pl.col("errors") / pl.col("total") >= 0.2)).alias("v04"),
                          (pl.col("susp") >= 1).alias("v05"),
                          pl.col("w").dt.date().alias("day")))


def prf(y, p):
    tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def main():
    e, tot = load()
    t0, t1 = e["ts"].min(), e["ts"].max()
    span = t1 - t0
    res = {"splits": {}}

    # 1. several splits
    for f in (0.5, 0.6, 0.7, 0.8):
        split = t0 + span * f
        w = windows(e, tot, split, dev_end(t1), harmless(e, t0, split))
        y = w["y"].to_numpy()
        res["splits"][f"train_{int(f * 100)}pct"] = {
            "test_from": str(split)[:10], "anomalous_windows": int(y.sum()),
            "a2-0.4": prf(y, w["v04"].to_numpy()), "a2-0.5": prf(y, w["v05"].to_numpy())}

    # 2. bootstrap over test days, 70% split
    split = t0 + span * 0.7
    w = windows(e, tot, split, dev_end(t1), harmless(e, t0, split))
    days = w["day"].unique().to_list()
    by_day = {d: g for (d,), g in w.group_by("day")}
    # per-day tp/fp/fn for both rules, then resample days
    stat = []
    for d in days:
        g = by_day[d]; y = g["y"].to_numpy()
        row = []
        for c in ("v04", "v05"):
            p = g[c].to_numpy()
            row += [(y & p).sum(), (~y & p).sum(), (y & ~p).sum()]
        stat.append(row)
    stat = np.array(stat, dtype=float)
    rng = np.random.default_rng(0)

    def f1(tp, fp, fn):
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    diffs = []
    for _ in range(1000):
        s = stat[rng.integers(0, len(stat), len(stat))].sum(axis=0)
        diffs.append(f1(*s[3:6]) - f1(*s[0:3]))
    diffs = np.array(diffs)
    res["bootstrap_70pct"] = {"test_days": len(days), "f1_gain_mean": round(float(diffs.mean()), 3),
                              "f1_gain_95ci": [round(float(np.quantile(diffs, 0.025)), 3), round(float(np.quantile(diffs, 0.975)), 3)],
                              "share_of_resamples_where_a2-0.5_wins": round(float((diffs > 0).mean()), 3)}

    # 3. sensitivity on a validation slice INSIDE training (learn on first 80% of train, score the last 20%)
    v_lo = t0 + span * 0.7 * 0.8
    grid = []
    for mc in (5, 10, 20, 50, 100):
        for ms in (0.01, 0.05, 0.1, 0.2):
            wv = windows(e, tot, v_lo, split, harmless(e, t0, v_lo, mc, ms))
            grid.append({"min_count": mc, "max_share": ms, "val_f1": prf(wv["y"].to_numpy(), wv["v05"].to_numpy())["f1"]})
    wv = windows(e, tot, v_lo, split, harmless(e, t0, v_lo))
    f1s = [g["val_f1"] for g in grid]
    res["sensitivity_validation"] = {"validation_from": str(v_lo)[:10], "grid": grid,
                                     "val_f1_range": [min(f1s), max(f1s)],
                                     "chosen_20_0.05_val_f1": next(g["val_f1"] for g in grid if g["min_count"] == 20 and g["max_share"] == 0.05),
                                     "a2-0.4_val_f1": prf(wv["y"].to_numpy(), wv["v04"].to_numpy())["f1"]}

    # 4. error analysis, 70% split
    seen = set(e.filter(pl.col("ts") < split)["template_id"].unique().to_list())
    harm = set(harmless(e, t0, split))
    lines = e.filter(pl.col("ts") >= split).with_columns(pl.col("template_id").is_in(list(harm)).alias("h"))
    fp_w = w.filter(pl.col("v05") & ~pl.col("y")).select("rack", "w")
    fn_w = w.filter(~pl.col("v05") & pl.col("y")).select("rack", "w")
    fp_lines = lines.join(fp_w, on=["rack", "w"]).filter(~pl.col("h"))
    fn_lines = lines.join(fn_w, on=["rack", "w"]).filter(pl.col("is_alert"))
    top = lambda d: (d.group_by("template_id").len().sort("len", descending=True).head(5)
                     .join(pl.read_parquet(DATA / "templates.parquet", columns=["template_id", "template"]), on="template_id", how="left")
                     .to_dicts())
    res["errors_70pct"] = {
        "false_alarm_windows": fp_w.height,
        "false_alarm_lines_from_templates_never_seen_in_training": round(float((~fp_lines["template_id"].is_in(list(seen))).mean()), 3) if fp_lines.height else None,
        "false_alarm_top_templates": top(fp_lines),
        "missed_windows": fn_w.height,
        "missed_because_template_was_marked_harmless": round(float(fn_lines["template_id"].is_in(list(harm)).mean()), 3) if fn_lines.height else None,
        "missed_top_templates": top(fn_lines),
    }
    (OUT / "compare_versions.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
