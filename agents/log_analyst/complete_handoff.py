"""Fill in what is missing or broken in Agent 1's hand-off files (data/processed/).

    python -m agents.log_analyst.complete_handoff [--data data/processed] [--force]

1. logs.parquet: recompute is_repeat (same node + same message as that node's previous line)
   and fill empty midplane values with "UNKNOWN". Rewritten row group by row group (low memory).
2. templates.parquet: template_id, example message, count, first_seen, alert_share (alert_share is
   built from labels: for exploration and slides only, never a detector input).
3. windows_1m_global.parquet: system-wide 1-minute windows, rack = "ALL".
4. profile.json: dataset profile + episode-gap sweep (10/30/60 min) + daily-cycle check.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq


def fix_logs(data: Path) -> dict:
    path = data / "logs.parquet"
    lz = pl.scan_parquet(path)
    keys = (lz.select("line_no", pl.col("node").fill_null("").hash().alias("n"),
                      pl.col("message").fill_null("").hash().alias("m"))
            .sort("n", "line_no")
            .with_columns(((pl.col("n") == pl.col("n").shift()) & (pl.col("m") == pl.col("m").shift()))
                          .fill_null(False).alias("rep"))
            .sort("line_no").select("rep").collect())
    rep = keys["rep"].to_numpy()
    del keys

    tmp = path.with_suffix(".tmp.parquet")
    src = pq.ParquetFile(path)
    schema = src.schema_arrow
    offset = 0
    with pq.ParquetWriter(tmp, schema, compression="zstd") as out:
        for i in range(src.num_row_groups):
            t = src.read_row_group(i)
            n = t.num_rows
            t = t.set_column(schema.get_field_index("is_repeat"), "is_repeat", pa.array(rep[offset:offset + n]))
            mp = t.column("midplane").to_pandas().fillna("UNKNOWN")
            t = t.set_column(schema.get_field_index("midplane"), "midplane", pa.array(mp, type=schema.field("midplane").type))
            out.write_table(t)
            offset += n
    src.close()
    del src
    import gc; gc.collect()
    assert offset == len(rep), "row count changed"
    os.replace(tmp, path)
    return {"repeat_lines": int(rep.sum()), "repeat_pct": round(100 * rep.mean(), 1)}


def _pattern(msgs: list) -> str:
    """Template text from example messages: keep words that agree in every example, else <*>."""
    toks = [m.split() for m in msgs if m]
    if not toks:
        return ""
    n = max(set(map(len, toks)), key=[len(t) for t in toks].count)   # most common length
    toks = [t for t in toks if len(t) == n]
    return " ".join(w[0] if len(set(w)) == 1 and not any(c.isdigit() for c in w[0]) else "<*>"
                    for w in zip(*toks))


def templates(data: Path) -> int:
    lz = pl.scan_parquet(data / "logs.parquet").filter(pl.col("parse_ok"))
    t = (lz.group_by("template_id")
         .agg(pl.col("message").first().alias("example_message"), pl.len().alias("count"),
              pl.col("ts").min().alias("first_seen"), pl.col("is_alert").mean().round(4).alias("alert_share"))
         .sort("count", descending=True).collect())
    ex = (lz.select("template_id", "message").group_by("template_id")
          .agg(pl.col("message").unique().head(200)).collect())
    pat = {r["template_id"]: _pattern(r["message"]) for r in ex.iter_rows(named=True)}
    t = t.with_columns(pl.col("template_id").replace_strict(pat, default="").alias("template")) \
         .select("template_id", "template", "count", "first_seen", "example_message", "alert_share")
    t.write_parquet(data / "templates.parquet")
    t.write_csv(data / "templates.csv")
    return t.height


def windows_1m_global(data: Path) -> int:
    lz = pl.scan_parquet(data / "logs.parquet").filter(pl.col("parse_ok"))
    first = lz.group_by("template_id").agg(pl.col("ts").min().dt.truncate("1m").alias("first_win"))
    w = (lz.with_columns(pl.col("ts").dt.truncate("1m").alias("win"))
         .join(first, on="template_id")
         .group_by("win")
         .agg(pl.len().alias("total"), pl.col("is_error").sum().cast(pl.Int64).alias("errors"),
              pl.col("template_id").n_unique().alias("unique_templates"),
              pl.col("template_id").filter(pl.col("win") == pl.col("first_win")).n_unique().alias("new_templates"),
              pl.col("is_alert").sum().cast(pl.Int64).alias("alerts"))
         .sort("win")
         .with_columns(pl.lit("ALL").alias("rack"), (pl.col("errors") / pl.col("total")).alias("error_ratio"))
         .rename({"win": "ts"})
         .select("ts", "rack", "total", "errors", "unique_templates", "new_templates", "error_ratio", "alerts")
         .collect())
    w.write_parquet(data / "windows_1m_global.parquet")
    return w.height


def episode_sweep(data: Path) -> list:
    from agents.log_analyst.node import build_episodes
    rows = []
    for gap in (10, 30, 60):
        e = build_episodes(data / "logs.parquet", gap)
        rows.append({"gap_min": gap, "episodes": e.height,
                     "median_duration_min": round(float(e["duration_min"].median()), 1),
                     "max_duration_h": round(float(e["duration_min"].max()) / 60, 1)})
    return rows


def daily_cycle(data: Path) -> dict:
    h = (pl.scan_parquet(data / "logs.parquet").group_by(pl.col("ts").dt.hour().alias("h")).len()
         .collect().sort("h"))
    # median-based so a few storm days don't fake a cycle; per-day hourly medians
    daily = (pl.scan_parquet(data / "logs.parquet")
             .group_by(pl.col("ts").dt.date().alias("d"), pl.col("ts").dt.hour().alias("h")).len()
             .group_by("h").agg(pl.col("len").median().alias("median_lines")).sort("h").collect())
    m = daily["median_lines"].to_numpy().astype(float)
    ratio = float(m.max() / max(m.min(), 1.0))
    return {"busiest_vs_quietest_hour_raw": round(float(h["len"].max() / max(h["len"].min(), 1)), 1),
            "busiest_vs_quietest_hour_median_day": round(ratio, 1),
            "has_daily_cycle": bool(ratio >= 2.0),
            "note": "raw ratio is dominated by storms; the median-day ratio is the one to trust"}


def complete(data: Path, force: bool = False) -> list:
    done = []
    lz = pl.scan_parquet(data / "logs.parquet")
    stats = lz.select(pl.col("is_repeat").mean(), pl.col("midplane").null_count()).collect().row(0)
    if force or stats[0] < 0.001 or stats[1] > 0:
        r = fix_logs(data)
        done.append(f"logs.parquet: is_repeat recomputed ({r['repeat_pct']}% repeats), empty midplane -> UNKNOWN")
    if force or not (data / "templates.parquet").exists():
        done.append(f"templates.parquet: {templates(data)} templates")
    if force or not (data / "windows_1m_global.parquet").exists():
        done.append(f"windows_1m_global.parquet: {windows_1m_global(data)} one-minute windows")
    if force or not (data / "profile.json").exists():
        from agents.log_analyst.node import profile
        prof = profile(data)
        prof["episode_gap_min"] = 30
        prof["episode_scope"] = "rack"
        prof["episode_sweep"] = episode_sweep(data)
        prof["daily_cycle"] = daily_cycle(data)
        prof["definitions"] = {
            "errors": "level in ERROR, SEVERE, FATAL, FAILURE",
            "is_repeat": "same node and same message as that node's previous line (flagged, never deleted)",
            "label / is_alert / alerts / alert_share": "dataset labels: evaluation and exploration only"}
        (data / "profile.json").write_text(json.dumps(prof, indent=2, default=str), encoding="utf-8")
        (data / "agent1_profile.json").write_text(json.dumps(prof, indent=2, default=str), encoding="utf-8")
        done.append("profile.json: profile + episode sweep + daily cycle")
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    print("\n".join(complete(Path(a.data), a.force)) or "nothing missing")
