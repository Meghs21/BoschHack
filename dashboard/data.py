"""Dashboard data layer (no Streamlit here, so it can be tested).

Reads only agent outputs and label-free hand-off columns. The operator views never show labels; the Scorecards
tab shows the evaluation files (which were graded with labels) as numbers only.

Replay ("as of T"): an incident appears once Agent 4 has decided on it (decided_at <= T); its risk is the last live
entry at or before T; it is "active" while T < end. Every number shown as of T is computable at T, except the
recommendation text, which uses the incident's lines up to its end (flagged in the UI).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from evaluation.periods import dev_end

ORDER = {"High": 0, "Med": 1, "Low": 2}
TRAIN_END = datetime(2005, 11, 1, 6, tzinfo=timezone.utc)   # 70% split (evaluation.periods.train_split), shown as context only
DEV_END = dev_end(datetime.max.replace(tzinfo=timezone.utc))   # start of the sealed hold-out, for display only


def t(s) -> datetime:
    return s if isinstance(s, datetime) else datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def period(ts: datetime) -> str:
    return "train" if ts < TRAIN_END else ("dev-test" if ts < DEV_END else "hold-out")


def load(out: Path) -> dict:
    j = lambda f: json.loads((out / f).read_text(encoding="utf-8")) if (out / f).exists() else None
    inc = j("incidents.json") or []
    return {"incidents": {x["incident_id"]: x for x in inc}, "order": [x["incident_id"] for x in inc],
            "risk": {r["incident_id"]: r for r in j("risk.json") or []},
            "recs": {r["incident_id"]: r for r in j("recommendations.json") or []},
            "summary": j("run_summary.json"), "strict": j("scorecard_strict.json"), "risk_card": j("risk_scorecard.json"),
            "rec_card": j("recommendation_scorecard.json"), "pipeline_md": (out / "pipeline_scorecard.md").read_text(encoding="utf-8")
            if (out / "pipeline_scorecard.md").exists() else None, "evidence_check": j("evidence_check.json")}


def risk_as_of(r: dict, asof: datetime) -> str | None:
    """Risk known at `asof`: the last live entry at or before it (None before the first decision)."""
    seen = [e for e in r.get("live") or [] if t(e["at"]) <= asof]
    if seen:
        return seen[-1]["risk"]
    return r["risk"] if t(r["decided_at"]) <= asof else None


def queue(d: dict, asof: datetime | None = None) -> pl.DataFrame:
    """Every incident decided by `asof` (all if None): active first, then High -> Low, then newest. Low is never dropped."""
    rows = []
    for iid in d["order"]:
        x, r, rec = d["incidents"][iid], d["risk"].get(iid), d["recs"].get(iid) or {}
        if r is None:
            continue
        risk = r["risk_now"] if asof is None else risk_as_of(r, asof)
        if risk is None:
            continue
        start, end = t(x["start"]), t(x["end"])
        racks = x["n_racks"] if asof is None else max([e["racks_so_far"] for e in r.get("live") or [] if t(e["at"]) <= asof] or [r["racks_now"]])
        active = asof is not None and asof < end
        rows.append({"incident": iid, "start": start, "risk": risk, "rank": ORDER[risk],
                     "status": "active" if active else "ended",
                     "priority": {"High": "P1", "Med": "P2", "Low": "P3"}[risk],
                     "what": rec.get("title", "-"), "owner": rec.get("owner", r.get("owner", "-")),
                     "racks": racks, "minutes": round(((min(asof, end) if asof else end) - start).total_seconds() / 60),
                     "upgraded": r.get("upgraded_at") is not None and (asof is None or t(r["upgraded_at"]) <= asof),
                     "verified": rec.get("verified"), "period": period(start)})
    if not rows:
        return pl.DataFrame()
    df = pl.DataFrame(rows).with_columns((pl.col("status") != "active").alias("_ended"))
    return df.sort(["_ended", "rank", "start"], descending=[False, False, True]).drop("rank", "_ended")


def per_day(d: dict) -> pl.DataFrame:
    """Incidents per day by final risk (risk_now)."""
    rows = [{"day": t(d["incidents"][i]["start"]).date(), "risk": d["risk"][i]["risk_now"]} for i in d["order"] if i in d["risk"]]
    return pl.DataFrame(rows).group_by("day", "risk").len().sort("day") if rows else pl.DataFrame()


def activity(processed: Path, every: str = "1h") -> pl.DataFrame:
    """System-wide log lines and error lines per hour (label-free columns only)."""
    return (pl.scan_parquet(processed / "windows_1m_global.parquet").select("ts", "total", "errors")
            .sort("ts").group_by_dynamic("ts", every=every).agg(pl.col("total").sum().alias("log lines"),
                                                                pl.col("errors").sum().alias("error lines")).collect())


def evidence(processed: Path, log_ids: list[str]) -> pl.DataFrame:
    """The cited log lines (no label columns)."""
    if not log_ids:
        return pl.DataFrame()
    return (pl.scan_parquet(processed / "logs.parquet").filter(pl.col("log_id").is_in(sorted(set(log_ids))))
            .select("log_id", "ts", "rack", "node", "level", "component", "template_id", "message").collect().sort("ts"))


def timeline(x: dict) -> pl.DataFrame:
    return pl.DataFrame([{"t": t(p["t"]), "racks so far": p["racks_so_far"]} for p in x.get("timeline") or []])
