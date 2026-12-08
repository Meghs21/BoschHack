"""Early-warning signals with evidence (Milestone 2).

    python -m evaluation.early_warnings

For every failure moment in the TEST period (episodes starting within 30 min of each other = one moment),
find Agent 2's earliest alert that fired 1-120 min BEFORE it started. Each hit is written with its
evidence: the rack, the signal that jumped, observed vs normal, the top templates and the real log lines.
Labels are used here only to say whether a failure followed. Agent 2 never saw them.

Writes data/outputs/early_warnings.json and data/outputs/early_warnings.md
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import duckdb
import polars as pl

from evaluation.evaluate import LEAD, MOMENT_GAP

DATA, OUT = Path("data/processed"), Path("data/outputs")


def split_time(train_fraction: float = 0.7, window_min: int = 5):
    from evaluation.periods import dev_end, train_split
    split, t1 = train_split(DATA / "windows_5m_rack.parquet", train_fraction, window_min)
    return split, dev_end(t1)   # never scores the sealed hold-out


def failure_moments(split, end) -> list[dict]:
    ep = (pl.read_parquet(DATA / "failure_episodes.parquet")
          .filter(pl.col("main_rack") != "UNKNOWN").sort("start"))
    ep = ep.with_columns(pl.col("start").dt.replace_time_zone("UTC") if ep.schema["start"].time_zone is None else pl.col("start"))
    ep = ep.filter((pl.col("start") >= split) & (pl.col("start") <= end))
    moments, cur = [], None
    for r in ep.iter_rows(named=True):
        if cur is None or r["start"] - cur["start"] > MOMENT_GAP:
            cur = {"start": r["start"], "racks": [], "categories": set(), "episode_ids": []}
            moments.append(cur)
        cur["racks"].append(r["main_rack"]); cur["categories"].add(r["main_category"]); cur["episode_ids"].append(r["episode_id"])
    for m in moments:
        m["racks"] = sorted(set(m["racks"])); m["categories"] = sorted(m["categories"])
    return moments


def main():
    split, end = split_time()
    an = pl.DataFrame(json.loads((OUT / "anomalies.json").read_text(encoding="utf-8")), infer_schema_length=None)
    an = an.with_columns(pl.col("window").struct.field("end").str.to_datetime(time_zone="UTC").alias("alert_time")) \
           .filter(pl.col("alert_time") >= split - LEAD).sort("alert_time")
    moments = failure_moments(split, end)
    con = duckdb.connect()
    logs_path = (DATA / "logs.parquet").as_posix()

    hits = []
    for m in moments:
        s = m["start"]
        cand = an.filter((pl.col("alert_time") < s) & (pl.col("alert_time") >= s - LEAD))
        if cand.is_empty():
            continue
        same = cand.filter(pl.col("service").is_in(m["racks"]))
        a = (same if not same.is_empty() else cand).row(0, named=True)   # earliest, same rack preferred
        ids = list(a["evidence_log_ids"] or [])[:5]
        lines = con.execute(f"SELECT log_id, ts, node, level, message FROM read_parquet('{logs_path}') "
                            f"WHERE log_id IN (SELECT unnest(?)) ORDER BY line_no", [ids]).df().to_dict("records") if ids else []
        hits.append({
            "failure_start": s, "failure_racks": m["racks"], "failure_categories": m["categories"],
            "episode_ids": m["episode_ids"][:5],
            "warning": {"anomaly_id": a["anomaly_id"], "rack": a["service"], "level": a["level"],
                        "alert_time": a["alert_time"], "signal": a["signal"],
                        "observed": a["observed"], "normal": a["baseline"], "z_score": a["score"]},
            "same_rack": a["service"] in m["racks"],
            "lead_min": round((s - a["alert_time"]).total_seconds() / 60, 1),
            "evidence_templates": [{"template_id": t["template_id"], "count": t["count"], "text": t["text"]}
                                   for t in (a["top_templates"] or [])[:3]],
            "evidence_log_lines": lines,
        })

    n = len(moments)
    summary = {
        "test_period": {"from": split, "to": end},
        "failure_moments_test": n,
        "warned_before_start": len(hits),
        "warned_before_start_pct": round(100 * len(hits) / max(n, 1), 1),
        "warned_on_same_rack": sum(h["same_rack"] for h in hits),
        "median_lead_min": float(pl.Series([h["lead_min"] for h in hits]).median()) if hits else None,
        "by_signal": dict(pl.Series([h["warning"]["signal"] for h in hits]).value_counts().iter_rows()) if hits else {},
        "note": "window-level alerts (before cooldown), so this can be slightly above recall_early in scorecard.json",
    }
    (OUT / "early_warnings.json").write_text(json.dumps({"summary": summary, "warnings": hits}, indent=2, default=str),
                                             encoding="utf-8")

    # human-readable: the best examples (same rack, longest lead) for the slides
    best = sorted([h for h in hits if h["same_rack"]], key=lambda h: -h["lead_min"])[:5]
    md = ["# Early warnings with evidence (test period, Agent 2 never saw labels)", "",
          f"- Failure moments in test: **{n}**",
          f"- Warned 1-120 min **before** the failure started: **{len(hits)} ({summary['warned_before_start_pct']}%)**,"
          f" {summary['warned_on_same_rack']} on the same rack",
          f"- Median lead: **{summary['median_lead_min']} min** (note: random alerts get a similar lead, so we don't sell the lead time, we sell the hit rate)",
          f"- Signal that fired: {summary['by_signal']}", ""]
    for i, h in enumerate(best, 1):
        w = h["warning"]
        md += [f"## Example {i}: {', '.join(h['failure_categories'])} failure on {', '.join(h['failure_racks'][:4])} at {h['failure_start']}",
               f"- **Warning**: {w['level']} alert on {w['rack']} at {w['alert_time']}, **{h['lead_min']} min before**",
               f"- **Why**: {w['signal']} was {w['observed']:.3g} vs normal {w['normal']:.3g} (z = {w['z_score']:.1f})",
               "- **Top templates**: " + "; ".join(f"`{t['text'][:80]}` x{t['count']}" for t in h["evidence_templates"]),
               "- **Evidence log lines**:"]
        md += [f"    - {r['log_id']} {r['ts']} {r['node']} {r['level']}: {str(r['message'])[:100]}" for r in h["evidence_log_lines"]]
        md.append("")
    (OUT / "early_warnings.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
