"""Agent 4 entry point: run(state) -> dict.

    python -m agents.risk.run [--data data/processed] [--out data/outputs]

Reads Agent 3's incidents (+ Agent 2 scores, Agent 1 logs). Reads no labels.
Writes risk.json (one record per incident, with reasons), risk.parquet (flat), risk_table.json (training rates),
risk_decisions.json.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import polars as pl

from evaluation.periods import train_split
from .config import VERSION, Config
from .features import build
from .score import classify, explain, rate_table


def run(state: dict) -> dict:
    data = Path(state.get("data_dir", "data/processed"))
    out = Path(state.get("out_dir", "data/outputs"))
    cfg = state.get("risk_config") or Config()
    incidents = state.get("incidents")
    if incidents is None and (out / "incidents.json").exists():
        incidents = json.loads((out / "incidents.json").read_text(encoding="utf-8"))
    if not incidents:
        return {"risks": [], "risk_decisions": ["Agent 4: no incidents to score"]}

    harmless = pl.read_csv(out / "harmless_templates.csv")["template_id"].to_list()
    tp = data / "templates.parquet"
    templates = dict(pl.read_parquet(tp, columns=["template_id", "template"]).iter_rows()) if tp.exists() else {}
    feats = classify(build(incidents, out / "scores.parquet", data / "logs.parquet", harmless, templates, cfg), cfg)

    split, _ = train_split(data / "windows_5m_rack.parquet", cfg.train_fraction, cfg.window_min)
    train = feats.filter(pl.col("start") < split)
    table = rate_table(train)          # outcome of FINISHED training incidents only
    by_id = {x["incident_id"]: x for x in incidents}
    risks = [explain(r, table, cfg, by_id[r["incident_id"]]) | {"risk_version": VERSION} for r in feats.iter_rows(named=True)]

    by = Counter(r["risk"] for r in risks)
    decisions = [
        f"{len(risks)} incidents scored at start + {cfg.window_min} min: " + ", ".join(f"{k} {by.get(k, 0)}" for k in ("High", "Med", "Low")),
        f"rate table learned on {table['incidents']} training incidents (before {split:%Y-%m-%d %H:%M}); base escalation rate "
        + ("n/a" if table["base_rate"] is None else f"{table['base_rate']:.0%}"),
        "training escalation rate by band: " + ", ".join(f"{x['risk']} {x['rate']:.0%} (n={x['n']})" for x in table["by_risk"]),
        f"live: {sum(r['upgraded_at'] is not None for r in risks)} incidents upgraded as their impact grew; now "
        + ", ".join(f"{k} {sum(r['risk_now'] == k for r in risks)}" for k in ("High", "Med", "Low")),
        "type -> owner (policy): " + ", ".join(f"{k} {v}" for k, v in Counter(r["type"] for r in risks).items()),
        f"matrix: no hint -> {list(cfg.matrix[0])}, >= 1 hint -> {list(cfg.matrix[1])} for impact single/multi/wide "
        f"(multi >= {cfg.multi_racks} racks, wide >= {cfg.wide_racks})",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "risk.json").write_text(json.dumps(risks, indent=1, default=str), encoding="utf-8")
    (out / "risk_table.json").write_text(json.dumps(table | {"split": str(split), "version": VERSION}, indent=1), encoding="utf-8")
    (out / "risk_decisions.json").write_text(json.dumps(decisions, indent=1), encoding="utf-8")
    nowr = {r["incident_id"]: (r["risk_now"], r["type"], r["upgraded_at"]) for r in risks}
    feats = feats.with_columns(pl.col("incident_id").replace_strict({k: v[0] for k, v in nowr.items()}).alias("risk_now"),
                               pl.col("incident_id").replace_strict({k: v[1] for k, v in nowr.items()}).alias("type"),
                               pl.col("route").alias("route_initial"))
    feats = feats.with_columns(pl.col("risk_now").replace_strict({"High": "investigate", "Med": "recommend", "Low": "note"}).alias("route"))
    feats.select("incident_id", "start", "decided_at", "risk", "risk_now", "type", "route", "route_initial", "impact", "n_hints", "racks_now",
                 "simultaneous_now", "same_rack_recent", "susp_now", "z_now").write_parquet(out / "risk.parquet")
    return {"risks": risks, "risk_decisions": decisions}


def main():
    ap = argparse.ArgumentParser(description="Agent 4: incident risk (likelihood x impact)")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="data/outputs")
    a = ap.parse_args()
    print("\n".join(run({"data_dir": a.data, "out_dir": a.out})["risk_decisions"]))


if __name__ == "__main__":
    main()
