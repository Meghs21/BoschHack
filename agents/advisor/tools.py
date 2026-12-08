"""Advisor tools: what an LLM (or a person, via the CLI) may call to answer questions about the system.

    python -m agents.advisor.tools                       # list tools
    python -m agents.advisor.tools get_incident '{"incident_id": "INC-0384"}'

Every tool is a plain function over the agents' outputs and label-free log columns; TOOLS holds JSON schemas in the
Anthropic / OpenAI tool format (name, description, input_schema). Rules:
- **No labels, ever** (no label / is_alert / failure episodes / scorecard internals beyond published numbers).
- **Past-only where it matters:** similar_incidents and rack_history only return incidents that ENDED before the reference time.
- **Bounded output:** every list has a limit, long text is cut, so a tool answer never floods the model's context.
- **Replay-safe:** Context(as_of=T) answers as of T: incidents appear once decided, risk / racks / duration are as of T,
  threads and evidence lines after T are hidden, log searches stop at T. (The recommendation text of a still-active incident was
  written from its lines up to its end; the tool marks it.)
- **check_answer** verifies an answer's log ids, racks and node names against the logs before it is shown (the same rules as
  Agent 5's evidence checker): the guard for LLM free text.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path

import polars as pl

from agents.recommender.check import LOG_ID, RACK, lookup
from agents.recommender.recommend import LOCATION, PRIORITY

LOG_COLS = ["log_id", "ts", "rack", "node", "level", "component", "template_id", "message"]   # never label columns
MAX_ROWS, MAX_TEXT = 50, 300


def _t(s) -> datetime:
    return s if isinstance(s, datetime) else datetime.fromisoformat(str(s).replace("Z", "+00:00").replace(" ", "T"))


def _cut(s, n=MAX_TEXT):
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _rows(df: pl.DataFrame) -> list[dict]:
    return [{k: (v.isoformat() if isinstance(v, datetime) else _cut(v) if isinstance(v, str) else v) for k, v in r.items()}
            for r in df.iter_rows(named=True)]


@dataclass
class Context:
    data_dir: Path = Path("data/processed")
    out_dir: Path = Path("data/outputs")
    as_of: datetime | None = None
    _cache: dict = field(default_factory=dict)

    def visible(self, iid: str) -> bool:
        r = self.risk.get(iid)
        decided = _t(r["decided_at"]) if r else _t(self.incidents[iid]["start"]) + timedelta(minutes=5)
        return self.as_of is None or decided <= self.as_of

    def clip(self, t: datetime) -> datetime:
        return t if self.as_of is None else min(t, self.as_of)

    def _json(self, name):
        if name not in self._cache:
            p = self.out_dir / name
            self._cache[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        return self._cache[name]

    @cached_property
    def incidents(self) -> dict:
        return {x["incident_id"]: x for x in self._json("incidents.json")}

    @cached_property
    def risk(self) -> dict:
        return {r["incident_id"]: r for r in self._json("risk.json")}

    @cached_property
    def recs(self) -> dict:
        return {r["incident_id"]: r for r in self._json("recommendations.json")}

    @cached_property
    def templates(self) -> dict:
        p = self.data_dir / "templates.parquet"
        return dict(pl.read_parquet(p, columns=["template_id", "template"]).iter_rows()) if p.exists() else {}

    def logs(self) -> pl.LazyFrame:
        return pl.scan_parquet(self.data_dir / "logs.parquet").select(LOG_COLS + ["is_error", "line_no"])


def _need(ctx: Context, iid: str) -> dict:
    if iid not in ctx.incidents or not ctx.visible(iid):
        raise KeyError(f"unknown incident {iid!r}" + (f" (or not decided by {ctx.as_of:%Y-%m-%d %H:%M})" if ctx.as_of else ""))
    return ctx.incidents[iid]


def _live(ctx: Context, iid: str) -> list:
    return [e for e in ctx.risk.get(iid, {}).get("live") or [] if ctx.as_of is None or _t(e["at"]) <= ctx.as_of]


def _racks_so_far(ctx: Context, x: dict) -> list:
    """Racks of the incident whose flagged 5-min window had ENDED by the replay clock (from Agent 2's scores)."""
    q = (pl.scan_parquet(ctx.out_dir / "scores.parquet").filter(
        pl.col("flag") & pl.col("rack").is_in(x["racks"]) & (pl.col("ts") >= _t(x["start"]))
        & (pl.col("ts") + pl.duration(minutes=5) <= ctx.as_of)).select("rack").unique().collect())
    return sorted(q["rack"].to_list())


def _brief(ctx: Context, iid: str) -> dict:
    x, r, rec = ctx.incidents[iid], ctx.risk.get(iid, {}), ctx.recs.get(iid, {})
    live = _live(ctx, iid)
    active = ctx.as_of is not None and ctx.as_of < _t(x["end"])
    end = ctx.clip(_t(x["end"]))
    return {"incident_id": iid, "start": x["start"], "end": None if active else x["end"], "active": active,
            "duration_min": round((end - _t(x["start"])).total_seconds() / 60, 1),
            "n_racks": max([e["racks_so_far"] for e in live] or [r.get("racks_now", x["n_racks"])]) if ctx.as_of else x["n_racks"],
            "risk_at_decision": r.get("risk"), "risk_now": (live[-1]["risk"] if live else r.get("risk")) if ctx.as_of else r.get("risk_now"),
            "category": rec.get("category"), "title": rec.get("title"), "owner": rec.get("owner")}


def _grew(x: dict) -> bool:
    """Label-free outcome (Agent 4's target): lasted >= 30 min or reached racks not in its first window."""
    return x["duration_min"] >= 30 or x["n_racks"] > x["spread"]["racks_first_window"]


# ------------------------------------------------------------------ tools
def list_incidents(ctx: Context, risk: str | None = None, category: str | None = None, rack: str | None = None,
                   start: str | None = None, end: str | None = None, active_at: str | None = None, limit: int = 20) -> dict:
    """Incidents matching all filters, highest current risk first, then newest."""
    order = {"High": 0, "Med": 1, "Low": 2}
    out = []
    for iid, x in ctx.incidents.items():
        if not ctx.visible(iid):
            continue
        b = _brief(ctx, iid)
        if risk and b["risk_now"] != risk or category and b["category"] != category or rack and rack not in x["racks"]:
            continue
        if start and _t(x["start"]) < _t(start) or end and _t(x["start"]) >= _t(end):
            continue
        if active_at and not (_t(x["start"]) <= ctx.clip(_t(active_at)) < _t(x["end"])):
            continue
        out.append(b)
    out.sort(key=lambda b: (order.get(b["risk_now"], 3), -_t(b["start"]).timestamp()))
    return {"total": len(out), "incidents": out[: min(int(limit), MAX_ROWS)]}


def get_incident(ctx: Context, incident_id: str) -> dict:
    """Everything the agents concluded about one incident: facts, risk with reasons, recommendation."""
    x = _need(ctx, incident_id)
    r, rec = ctx.risk.get(incident_id, {}), ctx.recs.get(incident_id, {})
    b = _brief(ctx, incident_id)
    keys = ("template_id", "text", "first", "first_log_id") + (() if b["active"] else ("lines", "racks"))
    threads = [{k: t[k] for k in keys} for t in x["threads"] if ctx.as_of is None or _t(t["first"]) <= ctx.as_of]
    racks = x["racks"] if not b["active"] else _racks_so_far(ctx, x)
    risk = {k: r.get(k) for k in ("risk", "impact", "hints", "reasons", "escalation_chance")} | {
        "risk_now": b["risk_now"], "live": _live(ctx, incident_id),
        "upgraded_at": r.get("upgraded_at") if r.get("upgraded_at") and ctx.clip(_t(r["upgraded_at"])) == _t(r["upgraded_at"]) else None}
    out = {**b, "racks": racks[:20], "kind": x["kind"], "origin": x.get("origin"), "threads": threads, "risk": risk,
           "recommendation": {k: rec.get(k) for k in ("priority", "category", "title", "owner", "means", "likely_cause", "urgency",
                                                      "actions", "why_this_category", "also_seen", "verified")}
                              | {"priority": PRIORITY.get(b["risk_now"], rec.get("priority"))}}   # follows the risk AS OF the clock
    if b["active"]:
        out["note"] = ("incident still active at the replay clock: racks/duration/risk are as of the clock; the recommendation text "
                       "was written from the incident's lines up to its end")
    else:
        out |= {"midplanes": x["midplanes"][:20], "spread": x.get("spread")}
    return out


def get_evidence(ctx: Context, incident_id: str, limit: int = 20) -> dict:
    """The log lines the recommendation cites (claim kind + the raw line)."""
    _need(ctx, incident_id)
    claims = ctx.recs.get(incident_id, {}).get("claims", [])
    ids = {c["log_id"] for c in claims} | {c.get("before_log_id") for c in claims} - {None}
    lines = lookup(ids, ctx.data_dir / "logs.parquet")
    lines = {i: v for i, v in lines.items() if ctx.as_of is None or _t(v["ts"]) <= ctx.as_of}
    rows = [{"log_id": i, "cited_as": sorted({c["kind"] for c in claims if i in (c["log_id"], c.get("before_log_id"))}),
             **{k: (v.isoformat() if isinstance(v, datetime) else _cut(v)) for k, v in lines[i].items()}}
            for i in sorted(lines, key=lambda i: lines[i]["ts"])]
    return {"incident_id": incident_id, "lines": rows[: min(int(limit), MAX_ROWS)], "total": len(rows)}


def search_logs(ctx: Context, start: str, end: str, rack: str | None = None, node: str | None = None,
                template_id: str | None = None, text: str | None = None, errors_only: bool = False, limit: int = 20) -> dict:
    """Raw log lines in [start, end), oldest first, with optional filters (no labels). Window capped at 24 h."""
    s, e = _t(start), ctx.clip(_t(end))
    if e - s > timedelta(hours=24):
        e = s + timedelta(hours=24)
    q = ctx.logs().filter(pl.col("ts").is_between(s, e, closed="left"))
    for col, v in (("rack", rack), ("node", node), ("template_id", template_id)):
        if v:
            q = q.filter(pl.col(col) == v)
    if text:
        q = q.filter(pl.col("message").str.contains(text, literal=True))
    if errors_only:
        q = q.filter(pl.col("is_error"))
    df = q.sort("ts", "line_no").head(min(int(limit), MAX_ROWS)).select(LOG_COLS).collect()
    return {"window": [s.isoformat(), e.isoformat()], "lines": _rows(df)}


def top_templates(ctx: Context, start: str, end: str, rack: str | None = None, errors_only: bool = True, limit: int = 10) -> dict:
    """Most frequent message types in [start, end) (window capped at 7 days)."""
    s, e = _t(start), ctx.clip(_t(end))
    e = min(e, s + timedelta(days=7))
    q = ctx.logs().filter(pl.col("ts").is_between(s, e, closed="left"))
    if rack:
        q = q.filter(pl.col("rack") == rack)
    if errors_only:
        q = q.filter(pl.col("is_error"))
    df = (q.group_by("template_id").agg(pl.len().alias("lines"), pl.col("rack").n_unique().alias("racks"),
                                        pl.col("log_id").first().alias("example_log_id"))
          .sort("lines", descending=True).head(min(int(limit), MAX_ROWS)).collect())
    return {"window": [s.isoformat(), e.isoformat()],
            "templates": [r | {"text": _cut(ctx.templates.get(r["template_id"], ""))} for r in df.iter_rows(named=True)]}


def similar_incidents(ctx: Context, incident_id: str, limit: int = 5) -> dict:
    """Earlier incidents (ENDED before this one started) with the same main category; shared racks first, then most recent.
    Outcome = lasted >= 30 min or reached new racks (label-free)."""
    x = _need(ctx, incident_id)
    cat, racks, s = ctx.recs.get(incident_id, {}).get("category"), set(x["racks"]), _t(x["start"])
    past = [y for y in ctx.incidents.values() if _t(y["end"]) <= ctx.clip(s) and ctx.recs.get(y["incident_id"], {}).get("category") == cat]
    past.sort(key=lambda y: (-len(racks & set(y["racks"])), -_t(y["start"]).timestamp()))
    out = [{**_brief(ctx, y["incident_id"]), "shared_racks": len(racks & set(y["racks"])), "grew": _grew(y)} for y in past]
    n = len(out)
    return {"incident_id": incident_id, "category": cat, "earlier_same_category": n,
            "share_that_grew": round(sum(o["grew"] for o in out) / n, 3) if n else None, "incidents": out[: min(int(limit), MAX_ROWS)]}


def rack_history(ctx: Context, rack: str, before: str, days: int = 7, limit: int = 20) -> dict:
    """Incidents on a rack that ENDED in the `days` before `before`, newest first."""
    b = ctx.clip(_t(before))
    xs = [y for y in ctx.incidents.values() if rack in y["racks"] and b - timedelta(days=days) <= _t(y["end"]) <= b]
    xs.sort(key=lambda y: -_t(y["start"]).timestamp())
    return {"rack": rack, "before": b.isoformat(), "days": days, "total": len(xs),
            "incidents": [_brief(ctx, y["incident_id"]) for y in xs[: min(int(limit), MAX_ROWS)]]}


def get_metrics(ctx: Context) -> dict:
    """Published dev-test numbers (labels used only to grade them; the hold-out is sealed)."""
    s = ctx._json("scorecard_strict.json") or {}
    r = ctx._json("risk_scorecard.json") or {}
    e = ctx._json("recommendation_scorecard.json") or {}
    a2 = s.get("agent2_a2-0.5_all", {}) if isinstance(s, dict) else {}
    return {"period": s.get("period") if isinstance(s, dict) else None,
            "detection": {k: a2.get(k) for k in ("detected", "warned_early", "alerts_right", "alert_moments_per_day")},
            "random_alerts_right": (s.get("random_time_shifted_avg20") or {}).get("alerts_right") if isinstance(s, dict) else None,
            "risk_bands": r.get("agent4") if isinstance(r, dict) else None,
            "risk_auc": r.get("ordinal_auc_escalated") if isinstance(r, dict) else None,
            "recommendation_category_agreement": (e.get("dev") or {}).get("main_eq_first_failure") if isinstance(e, dict) else None,
            "caveat": "BGL gives little warning before failures: risk ranks incidents, it does not forecast them."}


def check_answer(ctx: Context, text: str, incident_id: str | None = None) -> dict:
    """Verify every log id, rack and node/hardware name in `text`. Log ids must exist; with an incident, they must be on its racks
    and inside its time, and racks must be the incident's. Node names must appear in a cited line (node or message)."""
    ids = set(LOG_ID.findall(text))
    lines = lookup(ids, ctx.data_dir / "logs.parquet")
    problems = [f"{i} does not exist" for i in sorted(ids - set(lines))]
    x = ctx.incidents.get(incident_id) if incident_id else None
    if incident_id and x is None:
        problems.append(f"unknown incident {incident_id}")
    if x:
        s, e, racks = _t(x["start"]), _t(x["end"]), set(x["racks"])
        for i, ln in lines.items():
            if ln["rack"] not in racks or not (s <= _t(ln["ts"]) <= e):
                problems.append(f"{i} is not a line of {incident_id} (rack {ln['rack']}, {ln['ts']})")
        problems += [f"rack {r} is not part of {incident_id}" for r in sorted(set(RACK.findall(text)) - racks)]
    known = {ln["node"] for ln in lines.values()} | {m for ln in lines.values() for m in LOCATION.findall(ln["message"] or "")}
    if x:
        known |= set(x["midplanes"])
    problems += [f"{loc} is not backed by any cited line" for loc in sorted(set(LOCATION.findall(text)) - known)]
    return {"ok": not problems, "problems": problems, "checked": {"log_ids": len(ids), "racks": len(set(RACK.findall(text))),
                                                                  "locations": len(set(LOCATION.findall(text)))}}


# ------------------------------------------------------------------ schemas + dispatcher
_S, _I, _B = {"type": "string"}, {"type": "integer", "minimum": 1, "maximum": MAX_ROWS}, {"type": "boolean"}
_T = {"type": "string", "description": "UTC time, ISO 8601, e.g. 2005-11-18T13:35:00Z"}
_ID = {"type": "string", "description": "incident id, e.g. INC-0384"}
_RISK = {"type": "string", "enum": ["High", "Med", "Low"]}


def _tool(fn, props: dict, required: list):
    return {"name": fn.__name__, "description": " ".join(fn.__doc__.split()),
            "input_schema": {"type": "object", "properties": props, "required": required, "additionalProperties": False}}


REGISTRY = {f.__name__: f for f in (list_incidents, get_incident, get_evidence, search_logs, top_templates, similar_incidents,
                                    rack_history, get_metrics, check_answer)}
TOOLS = [
    _tool(list_incidents, {"risk": _RISK, "category": _S, "rack": {**_S, "description": "e.g. R02"}, "start": _T, "end": _T,
                           "active_at": _T, "limit": _I}, []),
    _tool(get_incident, {"incident_id": _ID}, ["incident_id"]),
    _tool(get_evidence, {"incident_id": _ID, "limit": _I}, ["incident_id"]),
    _tool(search_logs, {"start": _T, "end": _T, "rack": _S, "node": _S, "template_id": _S, "text": _S, "errors_only": _B, "limit": _I},
          ["start", "end"]),
    _tool(top_templates, {"start": _T, "end": _T, "rack": _S, "errors_only": _B, "limit": _I}, ["start", "end"]),
    _tool(similar_incidents, {"incident_id": _ID, "limit": _I}, ["incident_id"]),
    _tool(rack_history, {"rack": _S, "before": _T, "days": {"type": "integer", "minimum": 1, "maximum": 60}, "limit": _I},
          ["rack", "before"]),
    _tool(get_metrics, {}, []),
    _tool(check_answer, {"text": _S, "incident_id": _ID}, ["text"]),
]


def call(ctx: Context, name: str, args: dict | None = None) -> dict:
    """Run one tool. Unknown tools / bad arguments come back as {"error": ...} so the model can correct itself."""
    if name not in REGISTRY:
        return {"error": f"unknown tool {name!r}; tools: {sorted(REGISTRY)}"}
    schema = next(t for t in TOOLS if t["name"] == name)["input_schema"]
    args = args or {}
    extra = set(args) - set(schema["properties"])
    missing = set(schema["required"]) - set(args)
    if extra or missing:
        return {"error": f"bad arguments for {name}: unknown {sorted(extra)}, missing {sorted(missing)}"}
    try:
        return REGISTRY[name](ctx, **args)
    except (KeyError, ValueError, TypeError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


def main():
    ctx = Context()
    if len(sys.argv) < 2:
        for t in TOOLS:
            print(f"{t['name']}: {t['description']}")
        return
    print(json.dumps(call(ctx, sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}), indent=1, default=str))


if __name__ == "__main__":
    main()
