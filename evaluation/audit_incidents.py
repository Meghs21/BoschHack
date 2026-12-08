"""Human audit sheet for Agent 3: random test incidents + every test incident that matched no failure.

    python -m evaluation.audit_incidents   -> data/outputs/incident_audit.md

For each incident: what Agent 3 says, the first raw log lines around its origin, and whether a labelled failure
was nearby (labels shown for the auditor only). A reviewer ticks the boxes by reading the raw lines.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import polars as pl

from evaluation.early_warnings import split_time

DATA, OUT = Path("data/processed"), Path("data/outputs")


def main(n_random: int = 6):
    split, end = split_time()
    incs = [x for x in json.loads((OUT / "incidents.json").read_text(encoding="utf-8")) if split.strftime("%Y-%m-%dT%H:%M:%SZ") <= x["start"] < end.strftime("%Y-%m-%dT%H:%M:%SZ")]
    ep = pl.read_parquet(DATA / "failure_episodes.parquet")
    if ep.schema["start"].time_zone is None:
        ep = ep.with_columns(pl.col("start", "end").dt.replace_time_zone("UTC"))
    T = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))

    def nearby(x):
        return ep.filter((pl.col("start") >= T(x["start"]) - timedelta(hours=1)) & (pl.col("start") <= T(x["end"])))

    no_fail = [x for x in incs if nearby(x).is_empty()]
    rnd = random.Random(7).sample([x for x in incs if x not in no_fail], n_random)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")          # show raw lines in UTC like the incidents (DuckDB defaults to local time)
    src = f"read_parquet('{(DATA / 'logs.parquet').as_posix()}')"

    md = ["# Agent 3 incident audit (test period)", "",
          f"{len(incs)} test incidents. Below: {n_random} random ones and all {len(no_fail)} that matched no labelled failure.",
          "For each, check: [ ] racks right  [ ] origin right (or truly simultaneous)  [ ] kind right  [ ] threads make sense", ""]
    for title, group in (("Random sample", rnd), ("Incidents with NO labelled failure nearby", no_fail)):
        md += [f"## {title}", ""]
        for x in group:
            o, nb = x["origin"], nearby(x)
            md += [f"### {x['incident_id']}  {x['start']} → {x['end']} ({x['duration_min']} min)",
                   f"- **Agent 3:** {x['kind']}, {x['n_racks']} racks ({', '.join(x['racks'][:8])}{'…' if x['n_racks'] > 8 else ''}), "
                   f"origin {'simultaneous on ' + ', '.join(o['tied_racks'][:6]) if o['simultaneous'] else o['rack']}, "
                   f"{x['suspicious_lines']} suspicious lines, {len(x['anomaly_ids'])} Agent 2 alerts",
                   "- **Threads:** " + "; ".join(f"`{t['text'][:70]}` ×{t['lines']} on {t['racks']} racks" for t in x["threads"]),
                   f"- **Labels (auditor only):** {nb.height} failure episode(s) nearby"
                   + (f", categories {sorted(set(nb['main_category'].to_list()))}" if nb.height else ""),
                   "- **First raw lines:**"]
            if o["first_log_id"]:
                rows = con.execute(f"SELECT log_id, ts, node, level, component, message FROM {src} WHERE line_no >= "
                                   f"(SELECT line_no FROM {src} WHERE log_id = ?) AND rack IN (SELECT unnest(?)) "
                                   "ORDER BY line_no LIMIT 6", [o["first_log_id"], x["racks"]]).fetchall()
                md += [f"    - {r[0]} {str(r[1])[:19]} {r[2]} {r[3]} {r[4]}: {str(r[5])[:90]}" for r in rows]
            md.append("")
    (OUT / "incident_audit.md").write_text("\n".join(md), encoding="utf-8")
    print(f"{len(incs)} test incidents, {len(no_fail)} with no failure nearby -> {OUT / 'incident_audit.md'}")
    for x in no_fail:
        print(" ", x["incident_id"], x["kind"], x["n_racks"], "racks |", "; ".join(t["text"][:60] for t in x["threads"][:2]))


if __name__ == "__main__":
    main()
