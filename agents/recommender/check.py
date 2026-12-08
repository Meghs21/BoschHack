"""Agent 5 step 2: the evidence checker. Independent of recommend.py: it re-reads the cited lines from logs.parquet.

A recommendation passes only if
  1. every claim's log line exists, sits on one of the incident's racks and inside its time span;
  2. a thread claim's line has the claimed template, and the thread (template, lines, racks) is the one Agent 3 recorded;
     a node claim's line is on the claimed node and has one of the main category's templates;
  3. the playbook really puts each claimed thread in the claimed category;
  4. the action text names no log id, rack or hardware location that no claim (or the incident record) backs.
Problems go back to the recommender (graph loop): round 1 repairs from the source, round 2 drops what still fails.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import polars as pl

from agents.correlator.correlate import is_dump
from .playbook import categorize
from .recommend import LOCATION, claim_text

LOG_ID = re.compile(r"\bL-\d+\b")
RACK = re.compile(r"\bR\d\d\b(?!-)")


def lookup(ids, logs: Path) -> dict:
    ids = sorted({i for i in ids if i})
    if not ids:
        return {}
    q = (pl.scan_parquet(logs).filter(pl.col("log_id").is_in(ids))
         .select("log_id", "ts", "rack", "node", "template_id", "message").collect())
    return {r["log_id"]: r for r in q.iter_rows(named=True)}


def cited_ids(recs: list, incidents: dict) -> set:
    out = set()
    for r in recs:
        out |= {c["log_id"] for c in r["claims"]}
        out |= {c.get("before_log_id") for c in r["claims"]}
        out |= set(LOG_ID.findall(claim_text(r)))
        o = incidents[r["incident_id"]].get("origin") or {}
        out.add(o.get("first_log_id"))
    return out - {None}


def recount(recs: list, incidents: dict, logs: Path) -> dict:
    """Independent recount, per incident, of the main category's error lines on the incident's racks during it:
    {incident_id: {"lines": n, "nodes": k, "per_node": {node: n}}}. Used to verify spread and node claims."""
    want = {r["incident_id"]: next(c for c in r["claims"] if c["kind"] == "spread") for r in recs
            if any(c["kind"] == "spread" for c in r["claims"])}
    if not want:
        return {}
    tids = sorted({t for c in want.values() for t in c["templates"]})
    xs = [incidents[i] for i in want]
    lo, hi = min(_t(x["start"]) for x in xs), max(_t(x["end"]) for x in xs)
    q = (pl.scan_parquet(logs).filter(pl.col("is_error") & pl.col("template_id").is_in(tids) & pl.col("ts").is_between(lo, hi))
         .select("ts", "rack", "node", "template_id").collect())
    out = {}
    for i, c in want.items():
        x = incidents[i]
        m = q.filter(pl.col("rack").is_in(x["racks"]) & pl.col("template_id").is_in(c["templates"])
                     & pl.col("ts").is_between(_t(x["start"]), _t(x["end"])) & pl.col("node").is_not_null() & (pl.col("node") != ""))
        out[i] = {"lines": m.height, "nodes": m["node"].n_unique(), "per_node": dict(m.group_by("node").len().iter_rows())}
    return out


def _t(s) -> datetime:
    return s if isinstance(s, datetime) else datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def check(rec: dict, x: dict, lines: dict, templates: dict, counts: dict | None = None) -> list[dict]:
    bad = []
    racks, start, end = set(x["racks"]), _t(x["start"]), _t(x["end"])
    threads = {t["template_id"]: t for t in x["threads"]}
    in_cat = lambda tid: tid in threads and categorize(tid, threads[tid]["text"])["id"] == rec["category"] or         categorize(tid, templates.get(tid, ""))["id"] == rec["category"]

    def fail(i, why):
        bad.append({"incident_id": x["incident_id"], "claim": i, "reason": why})

    for i, c in enumerate(rec["claims"]):
        ln = lines.get(c["log_id"])
        if ln is None:
            fail(i, f"log line {c['log_id']} does not exist"); continue
        if ln["rack"] not in racks:
            fail(i, f"{c['log_id']} is on rack {ln['rack']}, not on the incident's racks"); continue
        if not (start <= _t(ln["ts"]) <= end):
            fail(i, f"{c['log_id']} at {ln['ts']} is outside the incident"); continue
        if c["kind"] == "thread":
            t = threads.get(c["template_id"])
            if t is None:
                fail(i, f"template {c['template_id']} is not a thread of the incident"); continue
            if (c["lines"], c["racks"]) != (t["lines"], t["racks"]):
                fail(i, f"{c['template_id']}: claims {c['lines']} lines / {c['racks']} racks, Agent 3 recorded {t['lines']} / {t['racks']}")
            same = is_dump(templates.get(ln["template_id"], "")) if c["template_id"] == "DUMP" else ln["template_id"] == c["template_id"]
            if not same:
                fail(i, f"{c['log_id']} has template {ln['template_id']}, not {c['template_id']}")
            if categorize(c["template_id"], t["text"])["id"] != c["category"]:
                fail(i, f"{c['template_id']} is not in category {c['category']}")
        elif c["kind"] == "node":
            if ln["node"] != c["node"]:
                fail(i, f"{c['log_id']} is on node {ln['node']}, not {c['node']}")
            if not in_cat(ln["template_id"]):
                fail(i, f"{c['log_id']} is not a line of the main category")
            if counts is not None and counts.get("per_node", {}).get(c["node"]) != c["lines"]:
                fail(i, f"node {c['node']}: claims {c['lines']} lines, logs have {counts.get('per_node', {}).get(c['node'])}")
        elif c["kind"] == "spread":
            if ln["template_id"] not in c["templates"] or not all(in_cat(t) for t in c["templates"]):
                fail(i, f"spread templates {c['templates']} are not all in category {rec['category']}")
            if counts is not None and (counts.get("lines"), counts.get("nodes")) != (c["lines"], c["nodes"]):
                fail(i, f"claims {c['lines']} lines on {c['nodes']} nodes, logs have {counts.get('lines')} on {counts.get('nodes')}")
        elif c["kind"] == "precursor":
            b = lines.get(c["before_log_id"])
            if c["category"] != rec["category"] or categorize(ln["template_id"], templates.get(ln["template_id"], ""))["id"] != c["category"]:
                fail(i, f"{c['log_id']} ({ln['template_id']}) is not a {rec['category']} line")
            if b is None or b["rack"] not in racks or not _t(ln["ts"]) < _t(b["ts"]):
                fail(i, f"{c['log_id']} does not come before {c['before_log_id']} on the incident's racks")
            elif not any(t["first_log_id"] == c["before_log_id"] and categorize(t["template_id"], t["text"])["id"] == c["before_category"]
                         for t in x["threads"]):
                fail(i, f"{c['before_log_id']} is not the first line of a {c['before_category']} thread")

    text = claim_text(rec)
    o = x.get("origin") or {}
    ok_ids = ({c["log_id"] for c in rec["claims"]} | {c.get("before_log_id") for c in rec["claims"]} | {o.get("first_log_id")}
              | {t["first_log_id"] for t in x["threads"][:1]})
    for lid in set(LOG_ID.findall(text)) - ok_ids:
        fail(None, f"action text cites {lid}, which no claim backs")
    for r in set(RACK.findall(text)) - racks:
        fail(None, f"action text names rack {r}, which is not in the incident")
    ok_loc = {c["node"] for c in rec["claims"] if c["kind"] == "node"}
    for c in rec["claims"]:
        ok_loc |= set(LOCATION.findall((lines.get(c["log_id"]) or {}).get("message") or ""))
    ok_loc |= set(x["midplanes"])
    for loc in set(LOCATION.findall(text)) - ok_loc:
        fail(None, f"action text names {loc}, which no cited line backs")
    return bad
