"""Agent 4 features: ONLY what is known at decision time = end of the incident's first 5-min window.

Per incident:
  now      racks_now, susp_now, z_now, serious_now, new_tpl_now, rare_now, error_ratio_now  (Agent 2 scores, first window)
           n_templates_now, app_share, io_share, dump_share, simultaneous_now, lead_template (suspicious lines, first window)
  history  inc_24h, same_rack_recent, lead_past_n, lead_past_rate, past_rate_all             (incidents that ENDED before now)
  time     hour
Target (training/scoring only, from Agent 3's finished incident): escalated = lasts >= escalate_min OR reaches new racks.
No labels are read here.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from agents.correlator.correlate import is_dump, node_type
from .config import Config

FEATURES = ["racks_now", "log_susp_now", "z_now", "serious_now", "new_tpl_now", "rare_now", "error_ratio_now",
            "n_templates_now", "app_share", "io_share", "dump_share", "simultaneous_now",
            "inc_24h", "same_rack_recent", "lead_past_n", "lead_past_rate", "past_rate_all", "hour_sin", "hour_cos"]


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def escalated(x: dict, cfg: Config) -> bool:
    return x["duration_min"] >= cfg.escalate_min or x["n_racks"] > x["spread"]["racks_first_window"]


def first_windows(incidents: list, scores: Path) -> pl.DataFrame:
    """Flagged rack-windows at each incident's start (= its first window)."""
    starts = pl.DataFrame({"incident_id": [x["incident_id"] for x in incidents],
                           "ts": [_t(x["start"]) for x in incidents]}).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))
    racks = pl.DataFrame([{"incident_id": x["incident_id"], "rack": r} for x in incidents for r in x["racks"]])
    s = pl.read_parquet(scores, columns=["rack", "ts", "flag", "serious", "z_max", "susp_errors", "new_templates",
                                         "rare_templates", "errors", "total"]).filter(pl.col("flag"))
    return starts.join(racks, on="incident_id").join(s, on=["rack", "ts"], how="inner")


def first_lines(fw: pl.DataFrame, logs: Path, harmless: list, window_min: int) -> pl.DataFrame:
    keys = fw.select("incident_id", "rack", pl.col("ts").alias("w"))
    return (pl.scan_parquet(logs)
            .filter(pl.col("parse_ok") & pl.col("is_error") & ~pl.col("template_id").is_in(harmless))
            .select("ts", "line_no", "rack", "component", "node", "template_id",
                    pl.col("ts").dt.truncate(f"{window_min}m").cast(fw.schema["ts"]).alias("w"))
            .join(keys.lazy(), on=["rack", "w"], how="inner")
            .with_columns(node_type().alias("node_type"))
            .sort("ts", "line_no").collect())


def build(incidents: list, scores: Path, logs: Path, harmless: list, templates: dict, cfg: Config) -> pl.DataFrame:
    fw = first_windows(incidents, scores)
    now = fw.group_by("incident_id").agg(
        pl.col("rack").n_unique().alias("racks_now"), pl.col("susp_errors").sum().alias("susp_now"),
        pl.col("z_max").max().alias("z_now"), pl.col("serious").any().cast(pl.Int8).alias("serious_now"),
        pl.col("new_templates").sum().alias("new_tpl_now"), pl.col("rare_templates").sum().alias("rare_now"),
        (pl.col("errors").sum() / pl.col("total").sum()).alias("error_ratio_now"))

    dumps = [t for t, txt in templates.items() if is_dump(txt)]
    L = first_lines(fw, logs, harmless, cfg.window_min)
    t0 = L.group_by("incident_id").agg(pl.col("ts").min().alias("t0"))
    per_rack = L.group_by("incident_id", "rack").agg(pl.col("ts").min().alias("tr")).join(t0, on="incident_id")
    sim = (per_rack.filter((pl.col("tr") - pl.col("t0")).dt.total_microseconds() <= cfg.tie_sec * 1e6)
           .group_by("incident_id").agg((pl.len() > 1).cast(pl.Int8).alias("simultaneous_now")))
    lines = L.group_by("incident_id").agg(
        pl.col("template_id").n_unique().alias("n_templates_now"),
        (pl.col("component") == "APP").mean().alias("app_share"),
        (pl.col("node_type") == "io_node").mean().alias("io_share"),
        pl.col("template_id").is_in(dumps).mean().alias("dump_share"),
        pl.col("template_id").mode().sort().first().alias("lead_template"))

    base = pl.DataFrame({"incident_id": [x["incident_id"] for x in incidents],
                         "start": [_t(x["start"]) for x in incidents],
                         "end": [_t(x["end"]) for x in incidents],
                         "escalated": [escalated(x, cfg) for x in incidents]})
    df = (base.join(now, on="incident_id", how="left").join(lines, on="incident_id", how="left")
          .join(sim, on="incident_id", how="left")
          .with_columns(pl.col("racks_now", "susp_now", "new_tpl_now", "rare_now", "n_templates_now",
                               "simultaneous_now", "serious_now").fill_null(0),
                        pl.col("z_now", "error_ratio_now", "app_share", "io_share", "dump_share").fill_null(0.0))
          .sort("start", "incident_id"))
    first_racks = {k[0]: set(g["rack"]) for k, g in fw.group_by("incident_id")}
    df = df.with_columns(_history(df, incidents, first_racks, cfg))
    h = pl.col("start").dt.hour().cast(pl.Float64) * (2 * np.pi / 24)
    return df.with_columns(pl.col("susp_now").cast(pl.Float64).log1p().alias("log_susp_now"),
                           h.sin().alias("hour_sin"), h.cos().alias("hour_cos"),
                           (pl.col("start") + timedelta(minutes=cfg.window_min)).alias("decided_at"))


def _history(df: pl.DataFrame, incidents: list, first_racks: dict, cfg: Config) -> list[pl.Series]:
    """Past-only: an earlier incident counts only once it has ENDED by this one's decision time (start + window)."""
    all_racks = {x["incident_id"]: set(x["racks"]) for x in incidents}
    ids, st, en = df["incident_id"].to_list(), df["start"].to_list(), df["end"].to_list()
    esc, lead = df["escalated"].to_list(), df["lead_template"].to_list()
    step, a = timedelta(minutes=cfg.window_min), cfg.prior_strength
    out = {k: [] for k in ("inc_24h", "same_rack_recent", "lead_past_n", "lead_past_rate", "past_rate_all")}
    for i in range(len(ids)):
        now = st[i] + step
        past = [j for j in range(i) if en[j] <= now]
        mine = first_racks.get(ids[i], set())
        rate = (sum(esc[j] for j in past) + 0.25 * a) / (len(past) + a)      # prior 0.25 before any history
        same = [j for j in past if lead[i] is not None and lead[j] == lead[i]]
        out["inc_24h"].append(sum(1 for j in range(i) if st[j] >= now - timedelta(hours=cfg.history_h)))
        out["same_rack_recent"].append(int(any(en[j] >= now - timedelta(hours=cfg.recur_h) and all_racks[ids[j]] & mine
                                               for j in past)))
        out["past_rate_all"].append(rate)
        out["lead_past_n"].append(len(same))
        out["lead_past_rate"].append((sum(esc[j] for j in same) + rate * a) / (len(same) + a))
    return [pl.Series(k, v) for k, v in out.items()]
