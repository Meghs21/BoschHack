"""Agent 3 entry point: run(state) -> dict.

    python -m agents.correlator.run [--data data/processed] [--out data/outputs] [--gap-min 10]

Writes incidents.json (full records) and incidents.parquet (one flat row per incident, for Agent 4 / dashboard).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import polars as pl

from .config import VERSION, Config
from .correlate import build_incidents, flagged_windows, group, suspicious_lines


def _flat(incidents: list) -> pl.DataFrame:
    return pl.DataFrame([{
        "incident_id": x["incident_id"], "start": x["start"], "end": x["end"], "duration_min": x["duration_min"],
        "level": x["level"], "kind": x["kind"], "n_racks": x["n_racks"], "n_midplanes": len(x["midplanes"]),
        "origin_rack": x["origin"]["rack"], "simultaneous": x["origin"]["simultaneous"],
        "racks_first_window": x["spread"]["racks_first_window"], "peak_racks": x["spread"]["peak_racks"],
        "minutes_to_peak": x["spread"]["minutes_to_peak"], "n_threads": x["n_threads"],
        "top_template": x["threads"][0]["template_id"] if x["threads"] else None,
        "suspicious_lines": x["suspicious_lines"], "flagged_windows": x["flagged_windows"], "max_z": x["max_z"],
        "n_anomalies": len(x["anomaly_ids"])} for x in incidents]).with_columns(
        pl.col("start", "end").str.to_datetime(time_zone="UTC"))


def run(state: dict) -> dict:
    data = Path(state.get("data_dir", "data/processed"))
    out = Path(state.get("out_dir", "data/outputs"))
    cfg = state.get("correlator_config") or Config()
    need = [out / "scores.parquet", out / "anomalies.json", out / "harmless_templates.csv", data / "logs.parquet"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        return {"incidents": [], "correlation_decisions": [f"Agent 3 skipped: missing {missing}"]}

    fw = flagged_windows(out / "scores.parquet")
    fw = fw.with_columns(pl.Series("inc", group(fw, cfg)))
    harmless = pl.read_csv(out / "harmless_templates.csv")["template_id"].to_list()
    lines = suspicious_lines(data / "logs.parquet", fw, harmless, cfg)
    anomalies = json.loads((out / "anomalies.json").read_text(encoding="utf-8"))
    tp = data / "templates.parquet"
    templates = dict(pl.read_parquet(tp, columns=["template_id", "template"]).iter_rows()) if tp.exists() else {}
    incidents = build_incidents(fw, lines, anomalies, templates, cfg)
    for x in incidents:
        x["correlator_version"] = VERSION

    n = len(incidents)
    multi = [x for x in incidents if x["n_racks"] > 1]
    decisions = [
        f"{fw.height} flagged windows ({len(anomalies)} Agent 2 alerts) -> {n} incidents "
        f"(gap {cfg.gap_min} min any rack, {cfg.same_rack_link_min} min same rack)",
        f"multi-rack incidents: {len(multi)} ({100 * len(multi) / max(n, 1):.0f}%); origin simultaneous in "
        f"{sum(x['origin']['simultaneous'] for x in multi)} of them",
        f"kind: {dict(Counter(x['kind'] for x in incidents))}",
        f"longest incident {max((x['duration_min'] for x in incidents), default=0):.0f} min; "
        f"incidents without any Agent 2 alert (cooldown-only): {sum(not x['anomaly_ids'] for x in incidents)}",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "incidents.json").write_text(json.dumps(incidents, indent=1, default=str), encoding="utf-8")
    if incidents:
        _flat(incidents).write_parquet(out / "incidents.parquet")
    (out / "correlation_decisions.json").write_text(json.dumps(decisions, indent=1), encoding="utf-8")
    return {"incidents": incidents, "correlation_decisions": decisions}


def main():
    ap = argparse.ArgumentParser(description="Agent 3: correlate anomalies into incidents")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="data/outputs")
    ap.add_argument("--gap-min", type=int, default=Config.gap_min)
    a = ap.parse_args()
    r = run({"data_dir": a.data, "out_dir": a.out, "correlator_config": Config(gap_min=a.gap_min)})
    print("\n".join(r["correlation_decisions"]))


if __name__ == "__main__":
    main()
