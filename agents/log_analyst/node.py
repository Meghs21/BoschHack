"""Agent 1 (Log Analyst) as a LangGraph node: run(state) -> dict.

1. If the hand-off files exist (and no rebuild is asked for), reuse them: never re-parse during a demo.
   Otherwise, parse the raw log with the team's parser (model/data_prep.py) into data/processed/.
2. Make sure failure_episodes.parquet exists (built from the labels; used ONLY for grading).
3. Repair / fill the hand-off files (complete_handoff.py): is_repeat, midplane, templates, 1-min windows, profile.
4. Write a small profile of the dataset into the shared state.

Agent 1 builds no detectors: that is Agent 2's job.
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import polars as pl

HANDOFF = ["logs.parquet", "windows_5m_rack.parquet"]
EPISODE_GAP_MIN = 30


def _parse_raw(raw_log: str, data: Path, max_lines=None) -> None:
    from model.data_prep import build_bgl_table, save_table   # team's Agent 1 parser
    table, templates, profile = build_bgl_table(raw_log, max_lines, 0)
    save_table(table, templates, profile, data, EPISODE_GAP_MIN, "rack", 5)


def build_episodes(logs: Path, gap_min: int = EPISODE_GAP_MIN) -> pl.DataFrame:
    """Alert lines on one rack less than gap_min apart form one failure episode (rack scope)."""
    a = (pl.scan_parquet(logs)
         .filter(pl.col("is_alert") & pl.col("parse_ok"))
         .select("ts", "rack", "label", "line_no")
         .sort("rack", "ts")
         .with_columns(((pl.col("rack") != pl.col("rack").shift())
                        | (pl.col("ts").diff() > timedelta(minutes=gap_min))).fill_null(True)
                       .cum_sum().alias("ep"))
         .group_by("ep")
         .agg(pl.col("ts").min().alias("start"), pl.col("ts").max().alias("end"),
              pl.len().alias("alert_lines"), pl.col("rack").first().alias("main_rack"),
              pl.col("label").mode().first().alias("main_category"),
              pl.col("line_no").head(5).alias("sample_line_nos"))
         .sort("start")
         .collect())
    return a.select(
        pl.format("EP-{}", pl.int_range(1, a.height + 1).cast(pl.Utf8).str.zfill(5)).alias("episode_id"),
        "start", "end", "alert_lines", "main_rack", "main_category",
        pl.col("sample_line_nos").list.eval(pl.format("L-{}", pl.element())).alias("sample_log_ids"),
        pl.lit(1).alias("n_racks"),
        ((pl.col("end") - pl.col("start")).dt.total_seconds() / 60).alias("duration_min"))


def profile(data: Path) -> dict:
    lz = pl.scan_parquet(data / "logs.parquet")
    p = lz.select(
        pl.len().alias("lines"),
        (~pl.col("parse_ok")).sum().alias("parse_failures"),
        pl.col("ts").min().alias("start"), pl.col("ts").max().alias("end"),
        (pl.col("is_alert").mean() * 100).round(2).alias("alert_pct"),
        pl.col("rack").filter(pl.col("rack") != "UNKNOWN").n_unique().alias("racks"),
        pl.col("template_id").n_unique().alias("templates"),
        (pl.col("is_repeat").mean() * 100).round(1).alias("repeat_pct"),
    ).collect().to_dicts()[0]
    fatal = lz.filter(pl.col("level") == "FATAL").select(
        pl.len().alias("fatal_lines"), (~pl.col("is_alert")).sum().alias("fatal_not_alert")).collect().to_dicts()[0]
    p.update(fatal)
    p["fatal_not_alert_pct"] = round(100 * p["fatal_not_alert"] / max(p["fatal_lines"], 1), 1)
    p["start"], p["end"] = str(p["start"]), str(p["end"])
    return p


def run(state: dict) -> dict:
    data = Path(state.get("data_dir", "data/processed"))
    data.mkdir(parents=True, exist_ok=True)
    steps = []
    have = all((data / f).exists() for f in HANDOFF)
    if state.get("rebuild_agent1") or not have:
        raw = state.get("raw_log")
        if not raw:
            missing = [f for f in HANDOFF if not (data / f).exists()]
            return {"agent1_status": "error", "error": f"Agent 1: missing {missing} in {data} and no raw_log given"}
        _parse_raw(raw, data, state.get("max_lines"))
        steps.append(f"parsed {raw} -> {data}")
    else:
        steps.append(f"reused cached hand-off files in {data}")

    ep_path = data / "failure_episodes.parquet"
    if not ep_path.exists() or state.get("rebuild_agent1"):
        eps = build_episodes(data / "logs.parquet")
        eps.write_parquet(ep_path)
        steps.append(f"built {eps.height} failure episodes ({EPISODE_GAP_MIN}-min gap, grading only)")
    else:
        steps.append("reused failure_episodes.parquet")

    # Repair / fill the hand-off: is_repeat, empty midplane, templates, 1-min windows, profile.
    # The team parser writes is_repeat with an exact-timestamp rule (only 4 lines on BGL), so after a
    # re-parse everything is redone (force); otherwise only what is missing or broken.
    from .complete_handoff import complete
    fixed = complete(data, force=bool(state.get("rebuild_agent1")))
    steps += [f"hand-off: {x}" for x in fixed] or ["hand-off complete, nothing to repair"]

    prof_path = data / "agent1_profile.json"
    if prof_path.exists() and not state.get("rebuild_agent1"):
        prof = json.loads(prof_path.read_text(encoding="utf-8"))
    else:
        prof = profile(data)
        prof_path.write_text(json.dumps(prof, indent=2, default=str), encoding="utf-8")
    return {"agent1_status": "ok", "profile": prof, "agent1_steps": steps}
