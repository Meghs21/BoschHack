"""Agent 5 step 1: one recommendation per incident, built from the playbook and the incident's own facts.

Every fact a recommendation states is a CLAIM with a log line id (check.py verifies each against logs.parquet):
  thread claim  "T50 'rts panic! ...': 93 lines on 3 racks, first L-123"       (from Agent 3's thread record)
  node claim    "R02-M1-N0-C:J12-U11: 12 lines of this category, e.g. L-456"   (counted from logs.parquet)
Actions are rendered only from the incident record and from claims, so nothing in the text is invented.
Reads no labels.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl

from .playbook import BY_ID, CAUSES, DUMP_CATEGORY, FALLBACK, NO_THREADS, categorize

VERSION = "a5-0.1"
PRIORITY = {"High": "P1 - handle first", "Med": "P2 - handle next", "Low": "P3 - handle later (never hidden)"}
LOCATION = re.compile(r"\bR\d\d-M\d(?:-[A-Z0-9]+)+(?::J\d+-U\d+)?\b")


@dataclass(frozen=True)
class Config:
    main_rule: str = "earliest"   # how the main category is picked among cause threads: earliest | most_lines (chosen on training)
    max_also: int = 3             # other categories listed
    max_nodes: int = 3            # node claims
    max_retries: int = 2          # checker -> recommender loop
    # "hardware before the symptom" (chosen on TRAINING incidents, 2026-12-08): if a line of a hardware category comes on the
    # incident's racks before the first job-abort / I/O-comm / kernel-crash line, the hardware is the main category.
    # memory_cpu only: adding interconnect turned 25 correct job aborts wrong on training.
    hardware_first: tuple = ("memory_cpu",)
    symptoms: tuple = ("job_abort", "io_node_comm", "kernel_crash")


def main_category(threads: list, rule: str = "earliest") -> tuple[dict, list, dict]:
    """(main category, main threads, other categories -> their threads). Crash dumps / unknown lines are never the main
    category while a known cause is present."""
    by: dict[str, list] = {}
    for t in threads:
        by.setdefault(categorize(t["template_id"], t["text"])["id"], []).append(t)
    causes = [c for c in by if c in CAUSES]
    if causes:
        key = (lambda c: min(t["first"] for t in by[c])) if rule == "earliest" else (lambda c: -sum(t["lines"] for t in by[c]))
        main = min(causes, key=lambda c: (key(c), CAUSES.index(c)))
    elif "unknown" in by:
        main = "unknown"
    elif by:
        main = DUMP_CATEGORY["id"]
    else:
        return NO_THREADS, [], {}
    return BY_ID[main], by[main], {c: v for c, v in by.items() if c != main}


def category_lines(incidents: list, logs: Path, extra: tuple = ()) -> pl.DataFrame:
    """Error lines of every thread template (+ `extra` templates, e.g. hardware ones), on its incident's racks, during the
    incident (incident_id attached)."""
    rows = [(x["incident_id"], r, tid) for x in incidents
            for tid in {t["template_id"] for t in x["threads"] if t["template_id"] != "DUMP"} | set(extra) for r in x["racks"]]
    if not rows:
        return pl.DataFrame(schema={"incident_id": pl.String, "log_id": pl.String, "ts": pl.Datetime("ns", "UTC"),
                                    "rack": pl.String, "node": pl.String, "template_id": pl.String})
    keys = pl.DataFrame(rows, schema=["incident_id", "rack", "template_id"], orient="row")
    span = pl.DataFrame({"incident_id": [x["incident_id"] for x in incidents],
                         "start": [x["start"] for x in incidents], "end": [x["end"] for x in incidents]}).with_columns(
        pl.col("start", "end").str.to_datetime(time_zone="UTC").dt.cast_time_unit("ns"))
    tids = keys["template_id"].unique().to_list()
    lo, hi = span["start"].min(), span["end"].max()
    lines = (pl.scan_parquet(logs).filter(pl.col("is_error") & pl.col("template_id").is_in(tids) & pl.col("ts").is_between(lo, hi))
             .select("log_id", "ts", "rack", "node", "template_id", "line_no").collect())
    return (lines.join(keys, on=["rack", "template_id"]).join(span, on="incident_id")
            .filter(pl.col("ts").is_between(pl.col("start"), pl.col("end"))).sort("incident_id", "line_no")
            .select("incident_id", "log_id", "ts", "rack", "node", "template_id"))


def node_claims(lines: pl.DataFrame, templates: list[str], k: int) -> list[dict]:
    """Nodes with the most lines of the main category's templates (ties: first seen)."""
    q = lines.filter(pl.col("template_id").is_in(templates) & pl.col("node").is_not_null() & (pl.col("node") != ""))
    if q.is_empty():
        return []
    per = q.with_row_index("i").group_by("node").agg(pl.len().alias("lines"), pl.col("log_id").first(), pl.col("i").min())
    top = per.sort(["lines", "i"], descending=[True, False]).head(k)
    spread = {"kind": "spread", "nodes": per.height, "lines": q.height, "templates": sorted(set(templates)), "log_id": q["log_id"][0]}
    return [spread] + [{"kind": "node", "node": n, "lines": c, "log_id": l} for n, c, l, _ in top.iter_rows()]


def thread_claim(t: dict, category: str) -> dict:
    return {"kind": "thread", "category": category, "template_id": t["template_id"], "text": t["text"],
            "lines": t["lines"], "racks": t["racks"], "log_id": t["first_log_id"]}


def _short(xs: list, n: int = 6) -> str:
    xs = list(xs)
    return ", ".join(xs[:n]) + (f" (+{len(xs) - n} more)" if len(xs) > n else "") if xs else "n/a"


def facts(x: dict, claims: list, messages: dict) -> dict:
    nodes = [c for c in claims if c["kind"] == "node"]
    sp = next((c for c in claims if c["kind"] == "spread"), None)
    plural = lambda n: f"{n} line" + ("" if n == 1 else "s")
    o = x.get("origin") or {}
    origin = (f"rack {o['rack']}" if o.get("rack") else f"simultaneous on {1 + len(o.get('tied_racks') or [])} racks") if o else "n/a"
    hw = []
    for c in claims:
        for loc in LOCATION.findall(messages.get(c["log_id"], "") or ""):
            if loc not in hw:
                hw.append(loc)
    return {"racks": _short(x["racks"]), "midplanes": _short(x["midplanes"]), "start": x["start"],
            "top_nodes": ((f"{plural(sp['lines'])} on {sp['nodes']} node(s); most: " if sp else "")
                          + _short([f"{c['node']} ({plural(c['lines'])}, e.g. {c['log_id']})" for c in nodes], 3)) if nodes else "the nodes in the evidence lines",
            "origin": origin + (f", first line {o['first_log_id']}" if o.get("first_log_id") else ""),
            "first_log_id": o.get("first_log_id") or (x["threads"][0]["first_log_id"] if x["threads"] else "n/a"),
            "hardware": _short(hw, 4) if hw else "none"}


def render(cat: dict, f: dict) -> list[str]:
    return [a.format(**f) for a in cat["actions"]]


def _t(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if isinstance(s, str) else s


def hardware_templates(templates: dict, cfg: Config) -> dict:
    """{template_id: category} for every Agent 1 template in a hardware_first category."""
    return {k: categorize(k, v)["id"] for k, v in templates.items() if categorize(k, v)["id"] in cfg.hardware_first}


def recommend(x: dict, risk: dict | None, lines: pl.DataFrame, messages: dict, cfg: Config = Config(),
              hw: dict | None = None, templates: dict | None = None) -> dict:
    hw, templates = hw or {}, templates or {}
    cat, main_threads, others = main_category(x["threads"], cfg.main_rule)
    pre = None
    if cat["id"] in cfg.symptoms and hw and main_threads:
        first = min(main_threads, key=lambda t: t["first"])
        early = lines.filter(pl.col("template_id").is_in(list(hw)) & (pl.col("ts") < _t(first["first"])))
        if early.height:
            p = early.row(0, named=True)
            others = {cat["id"]: main_threads, **others}
            cat = BY_ID[hw[p["template_id"]]]
            main_threads = others.pop(cat["id"], [])
            pre = {"kind": "precursor", "category": cat["id"], "template_id": p["template_id"],
                   "text": templates.get(p["template_id"], ""), "log_id": p["log_id"], "before_log_id": first["first_log_id"],
                   "before_category": [c for c, v in others.items() if first in v][0]}
    tids = [t["template_id"] for t in main_threads]
    if cat["id"] in cfg.hardware_first and hw:
        tids += sorted(set(lines.filter(pl.col("template_id").is_in(list(hw)))["template_id"].to_list()) - set(tids))
    claims = ([pre] if pre else []) + [thread_claim(t, cat["id"]) for t in main_threads]
    claims += node_claims(lines, tids, cfg.max_nodes) if tids else []
    also = sorted(others, key=lambda c: min(t["first"] for t in others[c]))[: cfg.max_also]
    for c in also:
        claims += [thread_claim(t, c) for t in others[c]]
    rnow = (risk or {}).get("risk_now") or (risk or {}).get("risk") or "Low"
    f = facts(x, claims, messages)
    return {"incident_id": x["incident_id"], "start": x["start"], "end": x["end"], "racks": x["racks"],
            "risk_now": rnow, "priority": PRIORITY[rnow], "route": (risk or {}).get("route"),
            "category": cat["id"], "title": cat["title"], "owner": cat["owner"],
            "why_this_category": (f"a {pre['category']} line ({pre['log_id']}) came before the first {pre['before_category']} line "
                                  f"({pre['before_log_id']}): the hardware fault most likely caused it" if pre else
                                  f"earliest known cause in the incident ({claims[0]['log_id']})" if cat["id"] in CAUSES else
                                  "no known cause pattern in the incident's threads"),
            "means": cat["means"], "likely_cause": cat["cause"], "urgency": cat["urgency"],
            "actions": render(cat, f),
            "also_seen": [{"category": c, "title": BY_ID[c]["title"], "owner": BY_ID[c]["owner"],
                           "templates": [t["template_id"] for t in others[c]]} for c in also],
            "claims": claims, "verified": None, "dropped_claims": [], "check_rounds": 0, "recommender_version": VERSION}


def rerender(rec: dict, x: dict, messages: dict) -> dict:
    """Re-render the actions from the claims that are left (after a repair or a drop)."""
    return rec | {"actions": render(BY_ID[rec["category"]], facts(x, rec["claims"], messages))}


def claim_text(rec: dict) -> str:
    """All free text of a recommendation that the checker must be able to back."""
    return " ".join(rec["actions"]) + " " + rec.get("why_this_category", "")
