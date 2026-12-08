"""Agent 4 risk: a transparent likelihood x impact matrix, decided at the end of an incident's first 5-min window.

  impact now   single (1 rack) / multi (2-7) / wide (>= 8 racks)           - known, certain
  hints        simultaneous start (several racks in the same second)       - measured escalation signals
               same rack had an incident in the last 6 h
  risk         Config.matrix[any hint][impact]  -> Low / Med / High
  chance       escalation rate of that matrix cell on TRAINING incidents (shown, never a hidden model)
  route        High -> investigate, Med -> recommend, Low -> note           (used by the graph; follows risk_now)
  live         at every new flagged window of the incident the IMPACT (racks hit so far) is updated and the risk follows the
               same matrix; hints stay as decided at the start. A fact about blast radius, not a forecast: predictive live
               hints (spreading, still active) won on training but lost on dev-test, so they are NOT used (CLAUDE.md, Agent 4).
  type/owner   POLICY, not learned: system/hardware -> system administrators, application/job -> job owner / scheduler.
               Type does not predict escalation (it flips between training and dev-test), so it never changes the risk.

Why not ML: logistic regression / GBM reached dev-test AUC 0.51-0.57 (see CLAUDE.md, Agent 4). The two hints
are the signals that held from training to dev-test, and a table is something an operator can check.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from .config import Config

IMPACT = ("single", "multi", "wide")
OWNER = {"system/hardware": "system administrators (hardware / operations)",
         "application/job": "job owner / scheduler (one job or its launch failed)",
         "unknown": "operator triage (no suspicious line to classify)"}
ROUTE = {"High": "investigate", "Med": "recommend", "Low": "note"}
ORDER = {"Low": 0, "Med": 1, "High": 2}
HINTS = {
    "simultaneous_now": "several racks failed in the same second (shared cause: job launch, midplane, network)",
    "same_rack_recent": "a rack here already had an incident in the last {recur_h} h (recurring problem)",
}


def impact(racks_now: int, cfg: Config) -> str:
    return "wide" if racks_now >= cfg.wide_racks else ("multi" if racks_now >= cfg.multi_racks else "single")


def classify(df: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Adds n_hints, impact, risk, route. Uses only decision-time features."""
    m = cfg.matrix
    return (df.with_columns((pl.col("simultaneous_now") + pl.col("same_rack_recent")).cast(pl.Int64).alias("n_hints"),
                            pl.col("racks_now").map_elements(lambda r: impact(r, cfg), return_dtype=pl.Utf8).alias("impact"))
              .with_columns(pl.struct("n_hints", "impact").map_elements(
                  lambda s: m[min(s["n_hints"], 1)][IMPACT.index(s["impact"])], return_dtype=pl.Utf8).alias("risk"))
              .with_columns(pl.col("risk").replace_strict(ROUTE).alias("route")))


def rate_table(train: pl.DataFrame) -> dict:
    """Escalation rates on TRAINING incidents: per matrix cell, per risk band, per hint. Counts included."""
    def rows(by):
        g = train.group_by(by).agg(pl.len().alias("n"), pl.col("escalated").sum().alias("escalated")).sort(by)
        return [{**{k: r[k] for k in by}, "n": r["n"], "rate": round(r["escalated"] / r["n"], 3)} for r in g.iter_rows(named=True)]
    hint_rows = {h: {str(v): next((r for r in rows([h]) if r[h] == v), {"n": 0, "rate": None}) for v in (0, 1)} for h in HINTS}
    if train.is_empty():
        return {"incidents": 0, "base_rate": None, "by_cell": [], "by_risk": [],
                "by_hint": {h: {"0": {"n": 0, "rate": None}, "1": {"n": 0, "rate": None}} for h in HINTS}}
    return {"incidents": train.height, "base_rate": round(float(train["escalated"].mean()), 3),
            "by_cell": rows(["n_hints", "impact"]), "by_risk": rows(["risk"]), "by_hint": hint_rows}


def failure_type(r: dict, app_share_for_job: float = 0.5) -> str:
    """From the first window's suspicious lines (known at decision time); same rule as Agent 3's kind."""
    if not r["n_templates_now"]:
        return "unknown"
    return "application/job" if r["app_share"] >= app_share_for_job else "system/hardware"


def live(incident: dict, r: dict, cfg: Config) -> list[dict]:
    """Risk at each new flagged window: impact from racks hit so far, hints fixed at the start. Only changes are kept."""
    hint = 1 if (r["simultaneous_now"] or r["same_rack_recent"]) else 0
    out = []
    for p in incident["timeline"]:
        at = (datetime.fromisoformat(p["t"].replace("Z", "+00:00")) + timedelta(minutes=cfg.window_min)).strftime("%Y-%m-%dT%H:%M:%SZ")
        imp = impact(p["racks_so_far"], cfg)
        risk = cfg.matrix[hint][IMPACT.index(imp)]
        if not out or risk != out[-1]["risk"]:
            why = (f"first decision: {p['racks_so_far']} rack(s)" if not out else
                   f"impact grew to {p['racks_so_far']} racks ({imp}) -> {risk}")
            out.append({"at": at, "racks_so_far": p["racks_so_far"], "impact": imp, "risk": risk, "reason": why})
    return out


def explain(r: dict, table: dict, cfg: Config, incident: dict | None = None) -> dict:
    """Per-incident record with the reasons spelled out."""
    band = next((x for x in table["by_risk"] if x["risk"] == r["risk"]), {"rate": None, "n": 0})
    hints = [{"hint": h, "text": HINTS[h].format(recur_h=cfg.recur_h),
              "escalation_rate_if_yes": table["by_hint"][h]["1"]["rate"],
              "escalation_rate_if_no": table["by_hint"][h]["0"]["rate"]} for h in HINTS if r[h]]
    reasons = [f"impact {r['impact']}: {r['racks_now']} rack(s) flagged in the first {cfg.window_min} min"]
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"
    reasons += [f"hint: {h['text']} (training: {pct(h['escalation_rate_if_yes'])} escalated vs "
                f"{pct(h['escalation_rate_if_no'])} without)" for h in hints]
    if not hints:
        reasons.append("no escalation hint")
    if band["rate"] is not None:
        reasons.append(f"{r['risk']} risk: {band['rate']:.0%} of {band['n']} training incidents in this band escalated "
                       f"(lasted >= {cfg.escalate_min} min or reached new racks); base rate {pct(table['base_rate'])}")
    else:
        reasons.append(f"{r['risk']} risk (no training incidents to measure this band yet)")
    tl = live(incident, r, cfg) if incident else []
    now = tl[-1]["risk"] if tl else r["risk"]
    ftype = failure_type(r)
    return {"incident_id": r["incident_id"], "decided_at": r["decided_at"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "risk": r["risk"], "risk_now": now, "route": ROUTE[now], "impact": r["impact"], "racks_now": r["racks_now"],
            "type": ftype, "owner": OWNER[ftype], "live": tl,
            "upgraded_at": next((x["at"] for x in tl if ORDER[x["risk"]] > ORDER[r["risk"]]), None),
            "escalation_chance": band["rate"], "hints": hints, "reasons": reasons,
            "context": {"suspicious_lines_now": r["susp_now"], "max_z_now": round(r["z_now"], 2),
                        "serious_now": bool(r["serious_now"]), "app_share": round(r["app_share"], 2),
                        "io_node_share": round(r["io_share"], 2), "lead_template": r["lead_template"]}}
