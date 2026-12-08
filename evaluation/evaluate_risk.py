"""Agent 4 scorecard on the DEV-TEST period (hold-out sealed).

    python -m evaluation.evaluate_risk   -> data/outputs/risk_scorecard.json

Targets per incident (scoring only):
  escalated          lasted >= 30 min or reached racks not in its first window (from Agent 3's finished incident)
  more_failures      a labelled failure episode on its racks starts AFTER the first window (labels, scoring only)
Per band: n, escalation rate, more-failures rate, median duration / racks. Plus ordinal AUC, High - Low gap with a
bootstrap CI, and ablations (impact only, hints only) and a random-band baseline with the same band sizes.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from agents.risk.config import Config
from agents.risk.features import escalated
from evaluation.early_warnings import split_time

DATA, OUT = Path("data/processed"), Path("data/outputs")
ORD = {"Low": 0, "Med": 1, "High": 2}


def T(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def targets(incidents: list, cfg: Config) -> pl.DataFrame:
    ep = pl.read_parquet(DATA / "failure_episodes.parquet")
    if ep.schema["start"].time_zone is None:
        ep = ep.with_columns(pl.col("start").dt.replace_time_zone("UTC"))
    rows = []
    for x in incidents:
        k, e = T(x["start"]) + timedelta(minutes=cfg.window_min), T(x["end"])
        later = ep.filter(pl.col("main_rack").is_in(x["racks"]) & (pl.col("start") >= k) & (pl.col("start") < e)).height
        rows.append({"incident_id": x["incident_id"], "escalated": escalated(x, cfg), "more_failures": later > 0,
                     "duration_min": x["duration_min"], "n_racks": x["n_racks"]})
    return pl.DataFrame(rows)


def bands(d: pl.DataFrame, col: str) -> dict:
    out = {}
    for b in ("Low", "Med", "High"):
        g = d.filter(pl.col(col) == b)
        out[b] = {"n": g.height,
                  "escalation_rate": round(float(g["escalated"].mean()), 3) if g.height else None,
                  "more_failures_rate": round(float(g["more_failures"].mean()), 3) if g.height else None,
                  "median_duration_min": float(g["duration_min"].median()) if g.height else None,
                  "median_racks": float(g["n_racks"].median()) if g.height else None}
    return out


def auc(d: pl.DataFrame, col: str, target: str = "escalated") -> float:
    return round(float(roc_auc_score(d[target].to_numpy(), d[col].replace_strict(ORD).to_numpy())), 3)


def live_view(incs: list, d: pl.DataFrame, cfg: Config) -> dict:
    """Live status updates: who gets upgraded, when, and step-level ranking of 'more to come' (static vs live)."""
    risk = {r["incident_id"]: r for r in json.loads((OUT / "risk.json").read_text(encoding="utf-8"))}
    esc = dict(zip(d["incident_id"], d["escalated"]))
    up = [x for x in incs if risk[x["incident_id"]]["upgraded_at"]]
    mins = [(T(risk[x["incident_id"]]["upgraded_at"]) - T(x["start"])).total_seconds() / 60 for x in up]
    y, s0, s1 = [], [], []
    for x in incs:
        r, e = risk[x["incident_id"]], T(x["end"])
        for p in x["timeline"]:
            now = T(p["t"]) + timedelta(minutes=cfg.window_min)
            y.append(int(x["n_racks"] > p["racks_so_far"] or (e - now).total_seconds() / 60 >= cfg.escalate_min))
            s0.append(ORD[r["risk"]])
            s1.append(ORD[[c for c in r["live"] if T(c["at"]) <= now][-1]["risk"]])
    ev = [i for i in esc if esc[i]]
    return {"upgraded_incidents": len(up), "upgraded_that_escalated": sum(esc[x["incident_id"]] for x in up),
            "median_minutes_start_to_upgrade": round(float(np.median(mins)), 1) if mins else None,
            "escalations_med_or_high_at_first_decision": round(float(np.mean([risk[i]["risk"] in ("Med", "High") for i in ev])), 3),
            "escalations_med_or_high_by_the_end": round(float(np.mean([risk[i]["risk_now"] in ("Med", "High") for i in ev])), 3),
            "step_auc_more_to_come": {"static": round(float(roc_auc_score(y, s0)), 3), "live": round(float(roc_auc_score(y, s1)), 3),
                                      "steps": len(y)},
            "note": "an upgrade follows growth that already happened: status, not prediction"}


def main(n_boot: int = 2000) -> dict:
    split, end = split_time()                                    # dev-test only: hold-out sealed
    res = score_period(split, end, n_boot)
    (OUT / "risk_scorecard.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res


def score_period(split, end, n_boot: int = 2000) -> dict:
    cfg = Config()
    incs = [x for x in json.loads((OUT / "incidents.json").read_text(encoding="utf-8"))
            if split <= T(x["start"]) < end]
    risk = pl.read_parquet(OUT / "risk.parquet")
    d = risk.join(targets(incs, cfg), on="incident_id", how="inner")
    m = cfg.matrix
    d = d.with_columns(
        pl.col("impact").replace_strict({"single": "Low", "multi": "Low", "wide": "Med"}).alias("impact_only"),
        pl.when(pl.col("n_hints") > 0).then(pl.lit("Med")).otherwise(pl.lit("Low")).alias("hints_only"))

    rng = np.random.default_rng(0)
    y, r = d["escalated"].to_numpy(), d["risk"].to_numpy()
    hi_lo, rand_aucs = [], []
    for _ in range(n_boot):
        i = rng.integers(0, d.height, d.height)
        yh, rl = y[i][r[i] == "High"], y[i][r[i] == "Low"]
        if len(yh) and len(rl):
            hi_lo.append(yh.mean() - rl.mean())
        rand_aucs.append(roc_auc_score(y, rng.permutation(d["risk"].replace_strict(ORD).to_numpy())))
    res = {
        "period": [str(split), str(end)], "incidents": d.height,
        "base_escalation_rate": round(float(y.mean()), 3), "base_more_failures_rate": round(float(d["more_failures"].mean()), 3),
        "agent4": bands(d, "risk"),
        "ordinal_auc_escalated": auc(d, "risk"), "ordinal_auc_more_failures": auc(d, "risk", "more_failures"),
        "high_minus_low_escalation": round(float(np.mean(hi_lo)), 3),
        "high_minus_low_95ci": [round(float(np.quantile(hi_lo, q)), 3) for q in (0.025, 0.975)],
        "share_of_escalations_flagged_med_or_high": round(float(d.filter(pl.col("escalated"))["risk"].is_in(["Med", "High"]).mean()), 3),
        "monotonic_on_dev": None,
        "ablations": {"impact_only_auc": auc(d, "impact_only"), "hints_only_auc": auc(d, "hints_only"),
                      "random_bands_same_sizes_auc_95pct": round(float(np.quantile(rand_aucs, 0.95)), 3)},
        "matrix": [list(row) for row in m],
    }
    res["live"] = live_view(incs, d, cfg)
    res["by_type"] = {t: {"n": g.height, "escalation_rate": round(float(g["escalated"].mean()), 3)}
                      for (t,), g in d.group_by("type") if "type" in d.columns}
    rates = [res["agent4"][b]["escalation_rate"] for b in ("Low", "Med", "High")]
    res["monotonic_on_dev"] = all(a is not None and b is not None and a <= b for a, b in zip(rates, rates[1:]))
    return res


if __name__ == "__main__":
    main()
